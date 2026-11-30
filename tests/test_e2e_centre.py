"""The rotation-centre workflow as the agent drives it over MCP: find the axis two ways, look at the picture, commit it, and see it in the Status."""
import asyncio

import pytest
from mcp import Client

from test_e2e import call, free_port, start, stop
from tomohub.synthetic import make_phantom_scan

pytestmark = pytest.mark.e2e


def test_agent_finds_and_commits_the_rotation_centre(tmp_path):
    folder = str(tmp_path / "data" / "ph")
    make_phantom_scan(folder, n_proj=181, shape=(9, 128), centre=61.8)
    ws, ui, mp = tmp_path / "ws", free_port(), free_port()
    proc = start(ws, tmp_path / "data", ui, mp, tmp_path / "s.log")
    try:
        async def session(c):
            err, b, _ = await call(c, "open_scan", workspace="ph", spec={"schema": 1, "name": "ph", "source": {"kind": "tiff_folder", "path": folder, "pattern": "*.tif", "darks": [0, 2],
                                    "flats": [2, 5], "projections": [5, 186]}, "angles": {"kind": "linspace", "start": 0.0, "stop": 180.0, "endpoint": True}, "geometry": {"kind": "parallel"},
                                    "detector_mask": {"pixels": [], "regions": []}, "selection": [], "rotation_centre": None, "notes": []})
            assert not err, b
            await call(c, "apply", patch={"sources": {"scan": {"workspace": "ph"}}, "panels": {"new:a": {"type": "centre", "params": {"from_col": 57, "to_col": 66, "step": 1, "pad_factor": 1.5, "bin": 1}}}})
            err, b, _ = await call(c, "analyze", what="rotation_centre", params={"method": "mirror"})
            assert not err and abs(b["result"]["centre"] - 61.8) < 0.4
            sweep = {"method": "sweep", "from_col": 57, "to_col": 66, "step": 1, "pad_factor": 1.5, "bin": 1}
            for _ in range(200):
                err, b, _ = await call(c, "analyze", what="rotation_centre", params=sweep)
                assert not err, b
                if "computing" not in b["result"]:
                    break
                await asyncio.sleep(0.1)
            assert abs(b["result"]["best"] - 61.8) < 0.4
            _, b2, imgs = await call(c, "snapshot", panel="p1", width=700, height=500)
            assert imgs and imgs[0][:4] == b"\x89PNG"
            err, b, _ = await call(c, "scan_edit", patch={"rotation_centre": {"column": 61.8, "method": "sweep", "evidence": "TV peak, row 4"}}, note="commit")
            assert not err and b["status"]["scan"]["rotation_centre"]["column"] == 61.8
            err, b, _ = await call(c, "scan_edit", patch={"rotation_centre": {"column": 900}})
            assert err and "out_of_range" in b
        async def go():
            async with Client(f"http://127.0.0.1:{mp}/mcp") as c:
                await session(c)
        asyncio.run(go())
    finally:
        stop(proc)


def test_agent_runs_a_reconstruction_job_and_looks_at_it(tmp_path):
    folder = str(tmp_path / "data" / "ph")
    make_phantom_scan(folder, n_proj=181, shape=(4, 96), centre=47.3, disks=((0.0, 0.0, 0.34, 0.02), (0.16, -0.1, 0.07, 0.06)))
    ws, ui, mp = tmp_path / "ws", free_port(), free_port()
    proc = start(ws, tmp_path / "data", ui, mp, tmp_path / "s.log")
    try:
        async def session(c):
            spec = {"schema": 1, "name": "ph", "source": {"kind": "tiff_folder", "path": folder, "pattern": "*.tif", "darks": [0, 2], "flats": [2, 5], "projections": [5, 186]},
                    "angles": {"kind": "linspace", "start": 0.0, "stop": 180.0, "endpoint": True}, "geometry": {"kind": "parallel"}, "detector_mask": {"pixels": [], "regions": []},
                    "selection": [], "rotation_centre": None, "notes": []}
            assert not (await call(c, "open_scan", workspace="ph", spec=spec))[0]
            await call(c, "apply", patch={"sources": {"scan": {"workspace": "ph"}}, "panels": {"new:s": {"type": "slice"}}})
            err, b, _ = await call(c, "run_job", kind="reconstruct", params={"backend": "numpy"})
            assert err and "no_rotation_centre" in b and "hint" in b                     # the agent is told what to do first
            await call(c, "scan_edit", patch={"rotation_centre": {"column": 47.3, "method": "known"}})
            err, b, _ = await call(c, "run_job", kind="reconstruct", params={"backend": "numpy", "dry_run": True})
            assert not err and b["result"]["estimate"]["volume_shape"] == [4, 96, 96]
            err, b, _ = await call(c, "run_job", kind="reconstruct", params={"backend": "numpy", "destripe": 0})
            assert not err and b["result"]["id"] == "r1"
            for _ in range(200):
                err, b, _ = await call(c, "jobs", action="poll", id="r1")
                if b["result"]["state"] in ("done", "failed"):
                    break
                await asyncio.sleep(0.1)
            assert b["result"]["state"] == "done" and b["result"]["meta"]["shape"] == [4, 96, 96]
            _, b, imgs = await call(c, "snapshot", panel="p1", width=500, height=400)
            assert imgs and imgs[0][:4] == b"\x89PNG"
            err, b, _ = await call(c, "describe", panel="p1")
            assert not err and b["result"]["recon"] == "r1" and b["result"]["plane"]["max"] > 0.01
        async def go():
            async with Client(f"http://127.0.0.1:{mp}/mcp") as c:
                await session(c)
        asyncio.run(go())
    finally:
        stop(proc)
