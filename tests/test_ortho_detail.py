"""The Ortho view shows finer detail as it is zoomed: the part of each plane on screen is fetched from a finer pyramid level and laid into the whole-plane picture. The volume has
voxel-sized checks on one side (grey at any coarser level) and 32-voxel blocks on the other (the same at every level, so they show whether the finer patch sits where it should)."""
import os
import time

import numpy as np
import pytest

from tomohub.hub import Hub
from test_volume_only import wait
from test_3d import pw
from test_e2e import free_port, http, start, stop

os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", "/myhome/tt_viewer/.browsers")
GL = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
TOP = {"azimuth": 0, "elevation": 89, "zoom": 8}                       # straight down on the axial plane, close up


def pattern():
    zz, yy, xx = np.mgrid[:33, :601, :603]                              # odd sizes: a coarse level covers a little more than the volume
    fine = ((yy + xx) % 2).astype(np.float32)
    blocks = (((yy // 32) + (xx // 32)) % 2).astype(np.float32) * 0.8 + 0.1
    return np.where(xx < 301, blocks, fine).astype(np.float32)


@pytest.fixture
def server(tmp_path):
    ws, ui, mp = tmp_path / "ws", free_port(), free_port()
    h = Hub(str(ws), read_roots=[str(tmp_path)])
    ids = []
    for name, v in (("checks", pattern()), ("flat", np.full((33, 601, 603), 0.5, np.float32))):
        np.save(tmp_path / f"{name}.npy", v)
        rid = h.import_volume("rv", str(tmp_path / f"{name}.npy"))["id"]
        assert wait(h, rid)["state"] == "done"
        for _ in range(200):
            if h.volume_meta(rid)["pyramid"]["state"] == "done":
                break
            time.sleep(0.1)
        ids.append(rid)
    proc = start(ws, tmp_path, ui, mp, tmp_path / "s.log")
    http(ui, "apply", {"patch": {"sources": {"scan": {"workspace": "rv"}}, "panels": {"new:o": {"type": "ortho", "params": {
        "recon": ids[0], "range": [0.0, 1.0], "colormap": "gray", "camera": TOP, "cursor": [16, 300, 301]}}}}})
    yield ui, ids
    stop(proc)


def open_page(p, ui, requests, block_tiles=False):
    pg = p.chromium.launch(args=GL).new_page(viewport={"width": 1300, "height": 1000}); errors = []
    pg.on("pageerror", lambda e: errors.append(str(e))); pg.on("request", lambda r: requests.append(r.url))
    if block_tiles:                                                     # as if there were no finer detail: the whole-plane picture alone
        pg.route("**/vtile?**", lambda route: route.abort())
    pg.goto(f"http://127.0.0.1:{ui}/")
    pg.wait_for_function("window.GL3 && GL3.p1 && GL3.p1.planes.z && GL3.p1.planes.y && GL3.p1.planes.x", timeout=60000)
    pg.evaluate("document.querySelector('canvas[data-gl=p1]').scrollIntoView({block: 'center'})")
    time.sleep(2.0)
    return pg, errors


def grey(pg):
    """A square of the canvas about its middle as grey values 0..1 (rows, columns)."""
    v = pg.evaluate("""() => { const c = document.querySelector('canvas[data-gl=p1]'), t = document.createElement('canvas'); t.width = 200; t.height = 200;
        const x = t.getContext('2d'); x.drawImage(c, c.width / 2 - 100, c.height / 2 - 100, 200, 200, 0, 0, 200, 200); const d = x.getImageData(0, 0, 200, 200).data;
        return Array.from({length: 40000}, (_, i) => d[4 * i] === d[4 * i + 1] && d[4 * i + 1] === d[4 * i + 2] ? d[4 * i] : -1); }""")
    a = np.array(v, float).reshape(200, 200) / 255.0
    a[a < 0] = np.nan                                                    # the coloured frames of the other two planes
    return a


def test_zooming_brings_in_finer_detail_in_the_right_place(server):
    ui, (checks, flat) = server
    with pw.sync_playwright() as p:
        pg, errors = open_page(p, ui, [], block_tiles=True)
        coarse = grey(pg)
        requests = []
        pg, errors = open_page(p, ui, requests)
        pg.wait_for_function("GL3.p1.det.z && GL3.p1.det.z.level === 0", timeout=30000); time.sleep(0.8)
        fine = grey(pg)
        # the 32-voxel blocks are on screen left of the middle, the voxel checks right of it (x grows to the right when looking down at azimuth 0)
        left, right = (slice(None), slice(0, 80)), (slice(None), slice(120, 200))
        assert np.nanstd(coarse[right]) < 0.05 and np.nanstd(fine[right]) > 0.12, (np.nanstd(coarse[right]), np.nanstd(fine[right]))       # grey before, checks after
        assert np.nanstd(coarse[left]) > 0.2
        assert np.nanmean(np.abs(fine[left] - coarse[left])) < 0.04, np.nanmean(np.abs(fine[left] - coarse[left]))                       # the blocks have not moved
        assert "level 0 where zoomed" in pg.evaluate("document.querySelector('#gip1').textContent")
        tiles = [u for u in requests if "vtile" in u and "axis=z" in u]
        assert tiles and len(tiles) <= 4 and all("level=0" in u and f"recon={checks}" in u for u in tiles), tiles                       # only what is on screen
        # zoomed far out, the whole-plane picture is enough: the patches go and nothing is asked for
        n0 = len(requests)
        http(ui, "apply", {"patch": {"panels": {"p1": {"params": {"camera": {**TOP, "zoom": 0.3}}}}}})
        pg.wait_for_function("Object.keys(GL3.p1.det).length === 0", timeout=15000); time.sleep(1.0)
        assert not [u for u in requests[n0:] if "vtile" in u]
        assert "where zoomed" not in pg.evaluate("document.querySelector('#gip1').textContent")
        # zoomed in somewhere else (moved sideways): the patch follows, and a new colour range needs no new data
        http(ui, "apply", {"patch": {"panels": {"p1": {"params": {"camera": {**TOP, "pan": [0.5, 0.4, 0]}}}}}})
        pg.wait_for_function("GL3.p1.det.z && GL3.p1.det.z.rect[0] > 0.3 && GL3.p1.det.z.rect[2] > 0.99", timeout=30000); time.sleep(0.8)
        assert np.nanstd(grey(pg)) > 0.12
        n0 = len(requests)
        http(ui, "apply", {"patch": {"panels": {"p1": {"params": {"range": [0.0, 4.0]}}}}}); time.sleep(3.0)
        assert 0.02 < np.nanstd(grey(pg)) < 0.07 and not [u for u in requests[n0:] if "vtile" in u or "oplane" in u]
        # moving the slice brings the detail of the new slice
        http(ui, "apply", {"patch": {"panels": {"p1": {"params": {"cursor": [5, 300, 301]}}}}})
        pg.wait_for_function("GL3.p1.det.z && GL3.p1.det.z.idx === 5", timeout=30000)
        assert not errors, errors


def test_both_sides_of_a_curtain_get_their_own_detail(server):
    ui, (checks, flat) = server
    with pw.sync_playwright() as p:
        requests = []
        pg, errors = open_page(p, ui, requests)
        http(ui, "apply", {"patch": {"panels": {"p1": {"params": {"display": "curtain", "against": flat, "split": 0.8}}}}})
        pg.wait_for_function("GL3.p1.det.z && GL3.p1.b.det.z", timeout=30000); time.sleep(0.8)
        assert pg.evaluate("[GL3.p1.det.z.rid, GL3.p1.b.det.z.rid]") == [checks, flat]
        assert np.nanstd(grey(pg)[:, 120:200]) > 0.12                       # left of the divider: the checks
        http(ui, "apply", {"patch": {"panels": {"p1": {"params": {"split": 0.2}}}}}); time.sleep(3.0)
        assert np.nanstd(grey(pg)) < 0.05                                  # now all of it is the flat volume
        http(ui, "apply", {"patch": {"panels": {"p1": {"params": {"display": "a"}}}}}); time.sleep(2.5)
        assert np.nanstd(grey(pg)[:, 120:200]) > 0.12
        assert not errors, errors


def test_slow_detail_is_said_to_be_loading_and_never_asks_for_more_than_three_tiles_at_once(server):
    ui, _ = server
    with pw.sync_playwright() as p:
        pg = p.chromium.launch(args=GL).new_page(viewport={"width": 1300, "height": 1000}); held = []
        pg.route("**/vtile?**", lambda route: held.append(route))             # a slow disk: the tiles are not answered until the test lets them
        pg.goto(f"http://127.0.0.1:{ui}/")
        pg.wait_for_function("window.GL3 && GL3.p1 && GL3.p1.planes.z && GL3.p1.planes.y && GL3.p1.planes.x", timeout=60000)
        pg.wait_for_function("document.querySelector('#gip1').textContent.includes('loading detail')", timeout=30000); time.sleep(1.5)
        pg.evaluate("1")
        assert len(held) == 3, len(held)
        for _ in range(60):                                                  # let them through one by one: the queue drains and the note goes
            while held:
                held.pop().continue_()
            time.sleep(0.2)
            if not pg.evaluate("document.querySelector('#gip1').textContent.includes('loading detail')"):
                break
        assert pg.evaluate("!!(GL3.p1.det.z && GL3.p1.det.x && GL3.p1.det.y)")
        assert "loading detail" not in pg.evaluate("document.querySelector('#gip1').textContent")
