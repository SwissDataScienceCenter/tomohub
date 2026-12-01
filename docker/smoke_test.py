"""Smoke test of an installed TomoHub on a GPU machine (run inside the image: `docker run --rm --gpus all IMAGE python /opt/tomohub/smoke_test.py`).

Starts the real viewer (`tomohub serve`) in the background on a synthetic phantom Scan and drives it through its MCP endpoint, as an agent would:
GPU reconstruction (ASTRA), pyramid, re-projection (ASTRA), Fourier volume (torch), a projection movie (ffmpeg); then, as a separate non-fatal check, server-side snapshots of the 3D
panels (needs EGL / the NVIDIA graphics driver capability; the browser's own WebGL drawing does not). Exit code 0 = everything required worked."""
import asyncio, base64, json, os, shutil, subprocess, sys, tempfile, time, urllib.request

from mcp import Client

from tomohub.hub import Hub
from tomohub.synthetic import make_phantom_scan

UI, MCP = int(os.environ.get("TOMOHUB_SMOKE_UI_PORT", 8091)), int(os.environ.get("TOMOHUB_SMOKE_MCP_PORT", 8776))
BASE = tempfile.mkdtemp(prefix="tomohub_smoke_", dir=os.environ.get("TOMOHUB_SMOKE_DIR"))       # a fresh private folder (never an existing one)
print("work folder:", BASE, flush=True)
spec, info = make_phantom_scan(f"{BASE}/data/ph", n_proj=720, shape=(48, 512), centre=255.4, stop=180.0, endpoint=False)
h = Hub(f"{BASE}/ws", f"{BASE}/scene.json", read_roots=[BASE]); h.open_scan("ph", spec=spec); h.apply({"sources": {"scan": {"workspace": "ph"}}})
h.scan_edit({"rotation_centre": {"column": 255.4}}); del h
log = open(f"{BASE}/serve.log", "w")
srv = subprocess.Popen(["tomohub", "serve", "--workspace", f"{BASE}/ws", "--scene", f"{BASE}/scene.json", "--root", BASE, "--port", str(UI), "--mcp-port", str(MCP)],
                       stdout=log, stderr=subprocess.STDOUT)


async def call(c, name, **a):
    r = await c.call_tool(name, a); t = next((b.text for b in r.content if b.type == "text"), "")
    return r.is_error, (json.loads(t) if t.startswith("{") and not r.is_error else t), [base64.b64decode(b.data) for b in r.content if b.type == "image"]


async def wait(c, jid, limit=900):
    t0 = time.time()
    while time.time() - t0 < limit:
        _, b, _ = await call(c, "jobs", action="poll", id=jid); st = b["result"]
        if st.get("state") in ("done", "failed", "cancelled", "interrupted"):
            print(f"  {jid}: {st['state']} in {time.time() - t0:.0f}s backend={st.get('backend')} {st.get('error') or ''}", flush=True)
            return st
        await asyncio.sleep(2)
    raise TimeoutError(jid)


async def main():
    problems, warnings = [], []
    for _ in range(90):                                                                     # wait for the viewer
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{UI}/state", timeout=2); break
        except Exception:
            await asyncio.sleep(1)
    else:
        return ["the viewer did not start: see " + f"{BASE}/serve.log"], []
    async with Client(f"http://127.0.0.1:{MCP}/mcp") as c:
        e, b, _ = await call(c, "apply", patch={"sources": {"scan": {"workspace": "ph"}}, "panels": {"new:a": {"type": "projection"}}}); assert not e, b
        e, b, _ = await call(c, "run_job", kind="reconstruct", params={"destripe": 0}); assert not e, b
        st = await wait(c, b["result"]["id"]); rid = b["result"]["id"]
        if st["state"] != "done": problems.append(f"reconstruction {st['state']}: {st.get('error')}")
        elif not str(st.get("backend", "")).startswith("astra"): problems.append(f"reconstruction ran on {st.get('backend')!r}, not on the GPU with ASTRA (is the GPU visible? docker --gpus all)")
        if st["state"] == "done":
            e, b, _ = await call(c, "apply", patch={"panels": {"new:v": {"type": "viewer", "params": {"recon": rid}}, "new:o": {"type": "ortho", "params": {"viewer": "p2"}},
                                                               "new:3": {"type": "volume3d", "params": {"recon": rid}}}}); assert not e, b
            for _ in range(90):                                                              # the pyramid is built by a worker the viewer starts
                _, v, _ = await call(c, "describe", panel="p2")
                if "building" not in json.dumps(v):
                    break
                await asyncio.sleep(2)
            for kind, backend in (("reproject", "astra"), ("fourier", "torch")):
                e, b, _ = await call(c, "run_job", kind=kind, params={"recon": rid}); assert not e, b
                st = await wait(c, b["result"]["id"])
                if st["state"] != "done": problems.append(f"{kind} {st['state']}: {st.get('error')}")
                elif not str(st.get("backend", "")).startswith(backend): problems.append(f"{kind} ran on {st.get('backend')!r}, expected {backend}")
            e, b, imgs = await call(c, "snapshot", panel="p2", width=400, height=300)
            if e or not imgs: problems.append("snapshot of the Slice viewer failed: " + str(b)[:200])
            e, b, _ = await call(c, "run_job", kind="movie", params={"panels": ["p1"], "sweep": {"kind": "projections", "from": 0, "to": 60, "step": 5}, "fps": 6, "size": [320, 240]})
            if e: problems.append("movie could not start: " + str(b)[:200])
            else:
                st = await wait(c, b["result"]["id"])
                if st["state"] != "done": problems.append(f"movie {st['state']}: {st.get('error')}")
            for pid, what in (("p3", "Ortho view"), ("p4", "Volume panel")):                # optional: server-side 3D pictures
                e, b, imgs = await call(c, "snapshot", panel=pid, width=400, height=300)
                if e or not imgs: warnings.append(f"server-side snapshot of the {what} failed (the browser still draws it with WebGL): {str(b)[:160]}")
    return problems, warnings


try:
    problems, warnings = asyncio.run(main())
finally:
    srv.terminate()
    try:
        srv.wait(15)
    except subprocess.TimeoutExpired:
        srv.kill()
for w in warnings:
    print("WARNING:", w)
for p in problems:
    print("PROBLEM:", p)
if not problems:
    shutil.rmtree(BASE, ignore_errors=True)
print("RESULT:", "ALL REQUIRED CHECKS PASSED" if not problems else "FAILED", flush=True)
sys.exit(1 if problems else 0)
