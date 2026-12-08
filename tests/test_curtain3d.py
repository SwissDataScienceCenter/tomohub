"""The curtain of the 3D panels (Ortho view, Volume panel): the first volume left of a vertical divider, `against` right of it, one camera and one colour range. Two imported
volumes make the sides easy to tell apart: `full` holds a bright block, `empty` holds nothing."""
import io
import json
import os
import time

import numpy as np
import pytest
from PIL import Image

from tomohub.hub import Hub
from test_volume_only import wait

os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", "/myhome/tt_viewer/.browsers")
pytest.importorskip("vtk")

SHOW = {"range": [0.0, 1.5], "colormap": "inferno"}


def volumes(h, tmp_path):
    full = np.zeros((32, 48, 48), np.float32)
    full[6:26, 10:38, 10:38] = 1.0
    ids = []
    for name, v in (("full", full), ("empty", np.zeros_like(full)), ("small", full[:16])):
        v = v + 0.01 * np.random.default_rng(0).random(v.shape).astype(np.float32)
        np.save(tmp_path / f"{name}.npy", v)
        rid = h.import_volume("rv", str(tmp_path / f"{name}.npy"))["id"]
        assert wait(h, rid)["state"] == "done"
        for _ in range(100):
            if h.volume_meta(rid)["pyramid"]["state"] == "done":
                break
            time.sleep(0.1)
        ids.append(rid)
    return ids


def warm(a):
    """Pixels of the block in the inferno colour map (the grey box and the background have none)."""
    return int(((a[..., 0] > 150) & (a[..., 1] > 50) & (a[..., 2] < 100)).sum())


@pytest.mark.parametrize("kind", ["ortho", "volume3d"])
def test_a_snapshot_shows_the_first_volume_left_of_the_divider_and_the_second_right(tmp_path, kind):
    h = Hub(workspace_root=str(tmp_path / "ws"), scene_path=str(tmp_path / "scene.json"), read_roots=[str(tmp_path)])
    try:
        full, empty, small = volumes(h, tmp_path)
        h.apply({"sources": {"scan": {"workspace": "rv"}}, "panels": {"new:a": {"type": kind, "params": {"recon": full, **SHOW}}}})
        shot = lambda **params: (h.apply({"panels": {"p1": {"params": params}}}), np.asarray(Image.open(io.BytesIO(h.render_panel("p1", 400, 300).png)).convert("RGB"), int))[1]
        halves = lambda a: (warm(a[30:, :196]), warm(a[30:, 204:]))                         # below the volume names, clear of the divider
        left, right = halves(shot(display="a"))
        assert left > 1000 and right > 1000, (left, right)
        left, right = halves(shot(display="curtain", against=empty, split=0.5))
        assert left > 1000 and right < 0.15 * left, (left, right)                            # the Ortho view's coloured frames remain on the empty side
        left, right = halves(shot(against=full, recon=empty))
        assert right > 1000 and left < 0.15 * right, (left, right)
        assert warm(shot(recon=full, against=empty, split=1.0)) > 3 * warm(shot(split=0.0))
        if kind == "ortho":                                                                   # linked to a Slice viewer, the first volume is the viewer's
            h.apply({"panels": {"new:s": {"type": "viewer", "params": {"recon": full, **SHOW}}}})
            left, right = halves(shot(viewer="p2", recon=small, split=0.5))
            assert left > 1000 and right < 0.15 * left, (left, right)
            shot(viewer=None, recon=full, split=0.0)
        d = h.describe("p1")
        assert (d["display"], d["against"], d["split"]) == ("curtain", empty, 0.0)
        for against, words in ((None, "against"), (small, "Grid")):                           # refused in words, not drawn as if it were fine
            a = shot(against=against, split=0.5)
            assert warm(a) < 50, (words, warm(a))
    finally:
        h.gl.close()


def test_the_page_draws_both_volumes_and_the_divider_drags_without_turning_the_view(tmp_path):
    from test_3d import pw
    from test_e2e import free_port, http, start, stop
    ws, ui, mp = tmp_path / "ws", free_port(), free_port()
    h = Hub(str(ws), read_roots=[str(tmp_path)])
    full, empty, small = volumes(h, tmp_path)
    proc = start(ws, tmp_path, ui, mp, tmp_path / "s.log")
    try:
        http(ui, "apply", {"patch": {"sources": {"scan": {"workspace": "rv"}}, "panels": {
            "new:o": {"type": "ortho", "params": {"recon": full, **SHOW}}, "new:v": {"type": "volume3d", "params": {"recon": full, **SHOW}}}}})
        with pw.sync_playwright() as p:
            br = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = br.new_page(viewport={"width": 1300, "height": 1000}); errors = []; requests = []
            pg.on("console", lambda m: errors.append(m.text) if m.type == "error" and "400" not in m.text else None); pg.on("pageerror", lambda e: errors.append(str(e)))
            pg.on("request", lambda r: requests.append(r.url))
            pg.goto(f"http://127.0.0.1:{ui}/")
            pg.wait_for_function("window.GL3 && GL3.p1 && GL3.p1.planes.z && GL3.p1.planes.x && GL3.p2 && GL3.p2.vol", timeout=60000)
            params = lambda pid: json.loads(http(ui, "state")[2])["scene"]["panels"][pid]["params"]
            sides = lambda pid: pg.evaluate("""(pid) => { const c = document.querySelector('canvas[data-gl=' + pid + ']'), t = document.createElement('canvas'); t.width = c.width; t.height = c.height;
                const x = t.getContext('2d'); x.drawImage(c, 0, 0); const d = x.getImageData(0, 0, t.width, t.height).data, cut = GL3[pid].split * t.width; let l = 0, r = 0;
                for (let i = 0; i < d.length; i += 4) { if (d[i] > 150 && d[i + 1] > 50 && d[i + 2] < 100) { const cx = (i / 4) % t.width; if (cx < cut - 8) l++; else if (cx > cut + 8) r++; } } return [l, r]; }""", pid)
            label = lambda pid, k: pg.evaluate(f"(() => {{ const e = document.querySelector('[data-cl=\"{pid}:{k}\"]'); return getComputedStyle(e).display === 'none' ? null : e.textContent; }})()")
            shown = lambda: pg.evaluate("getComputedStyle(document.querySelector('[data-rec=p1]')).display !== 'none'")
            assert shown()                                                                       # an unlinked Ortho view lets the person choose its (left) volume
            pg.select_option("[data-rec=p1]", empty); time.sleep(1.8)
            assert params("p1")["recon"] == empty
            pg.select_option("[data-rec=p1]", full); time.sleep(1.8)
            for pid, ready in (("p1", "GL3.p1.b.planes.z && GL3.p1.b.planes.y && GL3.p1.b.planes.x"), ("p2", "GL3.p2.b.vol")):
                pg.evaluate("(pid) => document.querySelector('canvas[data-gl=' + pid + ']').scrollIntoView({block: 'center'})", pid)
                assert label(pid, "a") is None
                pg.select_option(f"[data-curt={pid}]", "curtain")                                  # the header: curtain, then the second volume
                pg.wait_for_function(f"getComputedStyle(document.querySelector('[data-against={pid}]')).display !== 'none'", timeout=15000)
                pg.wait_for_function(f"document.querySelector('#gi{pid}').textContent.includes('choose the second volume')", timeout=15000)
                pg.select_option(f"[data-against={pid}]", empty)
                pg.wait_for_function(f"GL3.{pid}.curtain === '{empty}' && {ready}", timeout=60000); time.sleep(1.0)
                assert (label(pid, "a"), label(pid, "b")) == (full, empty)
                assert "(curtain)" in pg.evaluate(f"document.querySelector('[data-title={pid}]').textContent")
                left, right = sides(pid)
                assert left > 1000 and right < 0.15 * left, (pid, left, right)
                # drag the divider to a quarter of the width: only a redraw, the camera stays
                box = pg.evaluate("(pid) => { const r = document.querySelector('canvas[data-gl=' + pid + ']').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; }", pid)
                n0, y, cam0 = len(requests), box[1] + box[3] * 0.6, params(pid)["camera"]              # (the two panels share a camera group)
                pg.mouse.move(box[0] + box[2] * 0.5, y); pg.mouse.down(); pg.mouse.move(box[0] + box[2] * 0.25, y, steps=6); pg.mouse.up(); time.sleep(1.8)
                assert abs(params(pid)["split"] - 0.25) < 0.02 and params(pid)["camera"] == cam0, params(pid)
                assert not [u for u in requests[n0:] if "vol3d" in u or "oplane" in u]
                assert sides(pid)[0] < 0.6 * left, (pid, sides(pid), left)                            # less of the first volume is on show
                # a drag anywhere else turns the view and leaves the divider
                pg.mouse.move(box[0] + box[2] * 0.7, y); pg.mouse.down(); pg.mouse.move(box[0] + box[2] * 0.8, y - 40, steps=6); pg.mouse.up(); time.sleep(1.8)
                assert params(pid)["camera"] != cam0 and abs(params(pid)["split"] - 0.25) < 0.02, params(pid)
                # a volume on another Grid is refused in words and the first one stays whole
                pg.select_option(f"[data-against={pid}]", small)
                pg.wait_for_function(f"document.querySelector('#gi{pid}').textContent.includes('Grid')", timeout=15000)
                assert pg.evaluate(f"GL3.{pid}.curtain") is None and label(pid, "a") is None
                pg.select_option(f"[data-curt={pid}]", "a"); time.sleep(1.8)
                assert params(pid)["display"] == "a" and "(curtain)" not in pg.evaluate(f"document.querySelector('[data-title={pid}]').textContent")
            assert not errors, errors
    finally:
        stop(proc)
