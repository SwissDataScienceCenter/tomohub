"""The Volume panel shows finer detail as it is zoomed: a block of a finer pyramid level, placed on what is seen in the middle of the view, is rendered inside the coarse volume.
The volume is a slab in the lower middle whose top face carries 3-voxel bumps (stripes in its brightness) that the coarse volume averages to a flat grey."""
import json
import os
import time

import numpy as np
import pytest

from tomohub.errors import TomoHubError
from tomohub.hub import Hub
from test_volume_only import wait
from test_3d import pw
from test_e2e import free_port, http, start, stop

os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", "/myhome/tt_viewer/.browsers")
GL = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
SHAPE = (201, 599, 601)                                                  # larger than 256: the browser's volume is level 2; odd sides
TOP = {"azimuth": 0, "elevation": 89, "zoom": 6}


def striped():
    v = np.zeros(SHAPE, np.float32)
    x = np.arange(SHAPE[2])
    v[40:161, 60:540, 60:540] = ((x[60:540] % 4) < 2).astype(np.float32) * 0.8 + 0.2           # 2-voxel stripes: gone at level 2
    return v


def make(tmp_path):
    h = Hub(str(tmp_path / "ws"), read_roots=[str(tmp_path)])
    ids = []
    for name, v in (("striped", striped()), ("flat", np.where(striped() > 0, 0.6, 0.0).astype(np.float32))):
        np.save(tmp_path / f"{name}.npy", v)
        rid = h.import_volume("rv", str(tmp_path / f"{name}.npy"))["id"]
        assert wait(h, rid)["state"] == "done"
        for _ in range(300):
            if h.volume_meta(rid)["pyramid"]["state"] == "done":
                break
            time.sleep(0.1)
        ids.append(rid)
    return h, ids


def test_a_block_of_a_level_is_that_part_of_the_volume_and_bad_boxes_are_refused(tmp_path):
    h, (rid, _) = make(tmp_path)
    a, got = h.volume_block(rid, 0, [30, 50, 55, 70, 58, 74], 0.0, 1.0)
    want = np.rint(np.clip(striped()[30:50, 55:70, 58:74], 0, 1) * 255).astype(np.uint8)
    assert got == rid and a.dtype == np.uint8 and np.array_equal(a, want)
    assert h.volume_block(rid, 1, [0, 101, 0, 40, 0, 40], 0.0, 1.0)[0].shape == (101, 40, 40)
    for box in ([0, 10, 0, 10, 0, 602], [5, 5, 0, 10, 0, 10], [0, 10, 0, 10], [0, 201, 0, 599, 0, 601]):
        with pytest.raises(TomoHubError):
            h.volume_block(rid, 0, box, 0.0, 1.0)
    with pytest.raises(TomoHubError):
        h.volume_block(rid, 7, [0, 1, 0, 1, 0, 1], 0.0, 1.0)


@pytest.fixture
def server(tmp_path):
    h, ids = make(tmp_path)
    ui, mp = free_port(), free_port()
    proc = start(tmp_path / "ws", tmp_path, ui, mp, tmp_path / "s.log")
    http(ui, "apply", {"patch": {"sources": {"scan": {"workspace": "rv"}}, "panels": {"new:v": {"type": "volume3d", "params": {
        "recon": ids[0], "range": [0.0, 1.0], "colormap": "gray", "mode": "volume", "threshold": 0.05, "opacity": 1.0, "camera": TOP}}}}})
    yield ui, ids
    stop(proc)


def open_page(p, ui, requests, block=False):
    pg = p.chromium.launch(args=GL).new_page(viewport={"width": 700, "height": 900}); errors = []
    pg.set_default_timeout(90000)
    pg.on("pageerror", lambda e: errors.append(str(e))); pg.on("console", lambda m: errors.append(m.text) if m.type == "error" and "Failed to load resource" not in m.text else None)
    pg.on("request", lambda r: requests.append(r.url))
    if block:                                                             # as if there were no finer detail
        pg.route("**/vol3d?**box=**", lambda route: route.abort())
    pg.goto(f"http://127.0.0.1:{ui}/")
    pg.wait_for_function("window.GL3 && GL3.p1 && GL3.p1.vol", timeout=90000)
    pg.evaluate("document.querySelector('canvas[data-gl=p1]').scrollIntoView({block: 'center'})")
    time.sleep(2.0)
    return pg, errors


def middle(pg):
    """Grey values of a square of the canvas about its middle."""
    v = pg.evaluate("""() => { const c = document.querySelector('canvas[data-gl=p1]'), t = document.createElement('canvas'); t.width = 160; t.height = 160;
        const x = t.getContext('2d'); x.drawImage(c, c.width / 2 - 80, c.height / 2 - 80, 160, 160, 0, 0, 160, 160); const d = x.getImageData(0, 0, 160, 160).data;
        return Array.from({length: 25600}, (_, i) => d[4 * i]); }""")
    return np.array(v, float).reshape(160, 160) / 255.0


def stripes(a):
    """How much a picture varies from column to column (the stripes run along y)."""
    return float(np.abs(np.diff(a.mean(axis=0))).mean())


def test_zooming_renders_a_finer_block_where_the_view_looks(server):
    ui, (striped_id, flat_id) = server
    with pw.sync_playwright() as p:
        pg, _ = open_page(p, ui, [], block=True)
        coarse = middle(pg)
        requests = []
        pg, errors = open_page(p, ui, requests)
        pg.wait_for_function("GL3.p1.blk && GL3.p1.blk.rid", timeout=90000); time.sleep(3.0)
        fine = middle(pg)
        blk = pg.evaluate("(({level, o, n, lo, size}) => ({level, o, n, lo, size}))(GL3.p1.blk)")
        assert blk["level"] == 0 and blk["n"][2] == SHAPE[0] and abs(blk["n"][0] - blk["n"][1]) <= 1 and blk["n"][0] > 256, blk       # the thin axis whole, the others wider for it
        assert stripes(fine) > 4 * stripes(coarse) and stripes(fine) > 0.01, (stripes(coarse), stripes(fine))
        assert "level 0 around the middle" in pg.evaluate("document.querySelector('#gip1').textContent")
        boxed = [u for u in requests if "box=" in u]
        assert len(boxed) == 1, boxed
        # zoomed far out: the coarse volume is as fine as the screen
        n0 = len(requests)
        http(ui, "apply", {"patch": {"panels": {"p1": {"params": {"camera": {**TOP, "zoom": 0.4}}}}}})
        pg.wait_for_function("GL3.p1.blk === null", timeout=90000); time.sleep(1.0)
        assert not [u for u in requests[n0:] if "box=" in u]
        assert "around the middle" not in pg.evaluate("document.querySelector('#gip1').textContent")
        # zoomed in on a corner: the block follows
        http(ui, "apply", {"patch": {"panels": {"p1": {"params": {"camera": {**TOP, "zoom": 10, "pan": [0.5, 0.5, 0]}}}}}})
        pg.wait_for_function("GL3.p1.blk && GL3.p1.blk.o[0] > 100 && GL3.p1.blk.o[1] > 100", timeout=90000)
        assert not errors, errors


def test_both_sides_of_a_curtain_get_the_same_block(server):
    ui, (striped_id, flat_id) = server
    with pw.sync_playwright() as p:
        pg, errors = open_page(p, ui, [])
        pg.wait_for_function("GL3.p1.blk && GL3.p1.blk.rid", timeout=90000)
        http(ui, "apply", {"patch": {"panels": {"p1": {"params": {"display": "curtain", "against": flat_id, "split": 0.8}}}}})
        pg.wait_for_function("GL3.p1.blk && GL3.p1.b.blk && GL3.p1.b.blk.rid", timeout=90000); time.sleep(3.0)
        a, b = pg.evaluate("[GL3.p1.blk, GL3.p1.b.blk].map(({rid, level, o, n}) => [rid, level, o, n])")
        assert a[0] == striped_id and b[0] == flat_id and a[1:] == b[1:], (a, b)
        assert stripes(middle(pg)) > 0.01
        assert not errors, errors


def test_the_block_is_placed_on_the_surface_seen_not_on_the_middle_of_the_volume(tmp_path):
    """A tall volume seen from above: the top face (z = 520 of 600) is far from the centre, and a 256-voxel block around the centre would not reach it."""
    v = np.zeros((600, 300, 300), np.float32)
    x = np.arange(300)
    v[40:520, 40:260, 40:260] = ((x[40:260] % 4) < 2).astype(np.float32) * 0.8 + 0.2
    np.save(tmp_path / "tall.npy", v)
    h = Hub(str(tmp_path / "ws"), read_roots=[str(tmp_path)])
    rid = h.import_volume("rv", str(tmp_path / "tall.npy"))["id"]
    assert wait(h, rid)["state"] == "done"
    for _ in range(300):
        if h.volume_meta(rid)["pyramid"]["state"] == "done":
            break
        time.sleep(0.1)
    ui, mp = free_port(), free_port()
    proc = start(tmp_path / "ws", tmp_path, ui, mp, tmp_path / "s.log")
    try:
        base = {"recon": rid, "range": [0.0, 1.0], "colormap": "gray", "threshold": 0.05, "opacity": 1.0, "camera": {**TOP, "zoom": 3}}          # closer, the camera would be inside the slab
        http(ui, "apply", {"patch": {"sources": {"scan": {"workspace": "rv"}}, "panels": {"new:v": {"type": "volume3d", "params": base}}}})
        with pw.sync_playwright() as p:
            pg, errors = open_page(p, ui, [])
            pg.wait_for_function("GL3.p1.blk && GL3.p1.blk.rid", timeout=90000); time.sleep(3.0)
            o, n = pg.evaluate("[GL3.p1.blk.o, GL3.p1.blk.n]")
            assert o[2] + n[2] >= 520 and o[2] >= 300, (o, n)                              # the top face is inside, and the block sits near it
            assert stripes(middle(pg)) > 0.01
            # the same as an iso-surface
            http(ui, "apply", {"patch": {"panels": {"p1": {"params": {"mode": "iso", "levels": [0.15]}}}}}); time.sleep(4.0)
            o, n = pg.evaluate("[GL3.p1.blk.o, GL3.p1.blk.n]")
            assert o[2] + n[2] >= 520 and o[2] >= 300, (o, n)
            assert not errors, errors
    finally:
        stop(proc)
