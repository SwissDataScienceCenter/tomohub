"""End to end: start the real server in a subprocess and talk to it over MCP like the agent does, then over HTTP like the browser, then restart."""
import asyncio
import base64
import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
from mcp import Client

from tomohub.synthetic import make_tiff_scan

pytestmark = pytest.mark.e2e


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start(ws, data, ui, mcp_port, log):
    proc = subprocess.Popen([sys.executable, "-m", "tomohub.cli", "serve", "--workspace", str(ws), "--root", str(data), "--port", str(ui), "--mcp-port", str(mcp_port)],
                            stdout=open(log, "w"), stderr=subprocess.STDOUT)   # a pipe nobody reads would stall the server
    t0 = time.time()
    while time.time() - t0 < 60:
        with socket.socket() as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", mcp_port)) == 0 and s.connect_ex(("127.0.0.1", ui)) == 0:
                time.sleep(0.5)
                return proc
        if proc.poll() is not None:
            raise RuntimeError(Path(log).read_text()[-2000:])
        time.sleep(0.3)
    proc.kill()
    raise RuntimeError("no start")


def stop(p):
    p.terminate()
    try:
        p.wait(10)
    except subprocess.TimeoutExpired:
        p.kill()


async def call(c, name, **a):
    r = await c.call_tool(name, a)
    text = next((b.text for b in r.content if b.type == "text"), "")
    return r.is_error, (json.loads(text) if text.startswith("{") and not r.is_error else text), [base64.b64decode(b.data) for b in r.content if b.type == "image"]


def http(port, path, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/{path}", data=None if body is None else json.dumps(body).encode(), method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, dict(r.headers), r.read()


def test_agent_and_browser_share_one_scene_and_survive_a_restart(tmp_path):
    folder = str(tmp_path / "data" / "scan")
    spec, info = make_tiff_scan(folder)
    open(f"{folder}/s.log", "w").write(f"Number of projections : {info['n_proj']}\nNumber of darks : 4\nNumber of flats : 6\nAngular step [deg] : 3.75\n")
    ws, ui, mp = tmp_path / "ws", free_port(), free_port()
    proc = start(ws, tmp_path / "data", ui, mp, tmp_path / "s.log")
    try:
        async def session(c):
            tools = {t.name for t in (await c.list_tools()).tools}
            assert {"status", "list_data", "open_scan", "scan_edit", "apply", "snapshot", "probe", "describe", "analyze", "undo", "history"} <= tools
            err, b, _ = await call(c, "list_data", path=folder)
            assert not err and b["listing"]["tiff_frames"]["count"] == info["n_proj"] + 13
            err, b, _ = await call(c, "open_scan", workspace="demo", path=folder)
            assert not err and b["result"]["proposed"] and b["result"]["evidence"]
            err, b, _ = await call(c, "apply", patch={"sources": {"scan": {"workspace": "demo"}}, "global": {"projection": 5},
                                                      "panels": {"new:a": {"type": "projection"}, "new:b": {"type": "frame_stats"}, "new:c": {"type": "sinogram", "params": {"row": 12}}}})
            assert not err and b["result"]["new_panels"] == {"new:a": "p1", "new:b": "p2", "new:c": "p3"} and b["status"]["scan_proposed"]
            err, b, _ = await call(c, "scan_edit", patch={"confirmed": True}, note="layout matches the log")
            assert not err and not b["status"]["scan_proposed"]
            err, b, _ = await call(c, "analyze", what="hot_pixels")
            assert not err and b["result"]["n_found"] >= 2
            err, b, _ = await call(c, "scan_edit", patch={"selection": [{"op": "drop", "indices": [info["bad_bright"]]}]}, note="flash")
            assert not err and b["status"]["scan"]["selection"]["n_selected"] == info["n_proj"] - 1
            err, b, _ = await call(c, "scan_edit", patch={"selection": [{"op": "drop", "indices": [9999]}]})
            assert err and "index_out_of_range" in b and "hint" in b, b                      # structured error through MCP
            for _ in range(60):                                                                 # frame stats run as a background job
                _, b, imgs = await call(c, "snapshot", panel="p2", width=400, height=300)
                if not b["status"]["jobs"]:
                    break
                await asyncio.sleep(0.2)
            assert imgs and imgs[0][:8] == b"\x89PNG\r\n\x1a\n"
            err, b, _ = await call(c, "probe", panel="p1", target={"pixel": [3, 4]})
            assert not err and set(b["result"]) >= {"raw_counts", "corrected", "attenuation"}
            return b["status"]["version"]
        async def go():
            async with Client(f"http://127.0.0.1:{mp}/mcp") as c:
                return await session(c)
        version = asyncio.run(go())

        # the browser's side of the same Scene
        _, _, body = http(ui, "state"); st = json.loads(body)
        assert st["version"] == version and sorted(st["scene"]["panels"]) == ["p1", "p2", "p3"]
        code, hd, body = http(ui, "tile?panel=p1&seq=1")
        assert code == 200 and int(hd["X-W"]) * int(hd["X-H"]) == len(body) == 24 * 40
        assert http(ui, "lut/viridis")[2].__len__() == 768
        code, hd, body = http(ui, "panel/p3.png?w=300&h=200"); assert body[:4] == b"\x89PNG"
        http(ui, "apply", {"patch": {"global": {"projection": 11}}, "note": "from the browser"})
        _, _, body = http(ui, "state"); assert json.loads(body)["scene"]["global"]["projection"] == 11
        assert json.loads(http(ui, "click", {"panel": "p3", "fx": 0.45, "fy": 0.5})[2])["patch"]["global"]["projection"] != 11
        assert "TomoHub" in http(ui, "")[2].decode()
    finally:
        stop(proc)

    # restart: the Scene and the Scan's analysis state come back
    ui2, mp2 = free_port(), free_port()
    proc = start(ws, tmp_path / "data", ui2, mp2, tmp_path / "s2.log")
    try:
        st = json.loads(http(ui2, "state")[2])
        assert sorted(st["scene"]["panels"]) == ["p1", "p2", "p3"] and st["scan"]["selection"]["n_selected"] == info["n_proj"] - 1 and not st["scan_proposed"]
    finally:
        stop(proc)
