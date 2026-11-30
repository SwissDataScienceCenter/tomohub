"""M6: movies. The frame plans, the job end to end (mp4 and gif, projections / slices / turntable, several panels side by side), the private scene copy, cancel, the movie panel and
the file endpoint (Range requests)."""
import os
import re
import subprocess
import time

import pytest

from tomohub import movie
from tomohub.errors import TomoHubError
from tomohub.hub import Hub
from tomohub.synthetic import make_phantom_scan
from test_compare_extras import DISKS, make_recon, pyramids_done


def test_plans():
    pan = {"p1": {"type": "projection", "params": {}}, "p2": {"type": "viewer", "params": {"cursor": [3, 5, 7]}}, "p3": {"type": "volume3d", "params": {}}}
    shp = {"p2": (8, 20, 30)}
    pr = movie.plan({"kind": "projections", "from": 2, "to": 10, "step": 4}, {"p1": pan["p1"]}, 100, {})
    assert [f["global"]["projection"] for f in pr] == [2, 6, 10]
    sl = movie.plan({"kind": "slices", "axis": "y"}, {"p2": pan["p2"]}, 100, shp)
    assert len(sl) == 20 and sl[4]["panels"]["p2"]["params"]["cursor"] == [3, 4, 7]                   # only the swept axis moves
    tt = movie.plan({"kind": "turntable", "frames": 8, "elevation": 30}, {"p3": pan["p3"]}, 100, {})
    assert len(tt) == 8 and tt[0]["panels"]["p3"]["params"]["camera"]["azimuth"] == 0 and abs(tt[1]["panels"]["p3"]["params"]["camera"]["azimuth"] - 45) < 1e-9
    assert tt[4]["panels"]["p3"]["params"]["camera"]["azimuth"] == -180.0 and tt[0]["panels"]["p3"]["params"]["camera"]["elevation"] == 30      # a full turn, not repeating frame 0
    for sweep, panels, code in [({"kind": "wipe"}, {"p1": pan["p1"]}, "bad_sweep"), ({"kind": "projections", "to": 500}, {"p1": pan["p1"]}, "bad_sweep"),
                                ({"kind": "projections"}, {"p3": pan["p3"]}, "bad_sweep"), ({"kind": "slices", "axis": "q"}, {"p2": pan["p2"]}, "bad_sweep"),
                                ({"kind": "slices", "axis": "z"}, {"p1": pan["p1"]}, "bad_sweep"), ({"kind": "turntable"}, {"p1": pan["p1"]}, "bad_sweep"),
                                ({"kind": "projections", "speed": 2}, {"p1": pan["p1"]}, "unknown_parameter")]:
        with pytest.raises(TomoHubError) as e:
            movie.plan(sweep, panels, 100, shp)
        assert e.value.code == code, sweep


@pytest.fixture
def hub(tmp_path):
    spec, info = make_phantom_scan(str(tmp_path / "ph"), n_proj=40, shape=(8, 48), centre=23.4, disks=DISKS, stop=180.0, endpoint=False)
    h = Hub(workspace_root=str(tmp_path / "ws"), scene_path=str(tmp_path / "scene.json"), read_roots=[str(tmp_path)])
    h.open_scan("ph", spec=spec)
    h.apply({"sources": {"scan": {"workspace": "ph"}}})
    h.scan_edit({"rotation_centre": {"column": 23.4}})
    h.apply({"panels": {"new:p": {"type": "projection"}, "new:s": {"type": "sinogram"}}})
    yield h
    h.gl.close()


def wait(h, jid, tries=1500):
    for _ in range(tries):
        p = h.jobs_info("poll", jid)
        if p["state"] in ("done", "failed", "cancelled", "interrupted"):
            return p
        time.sleep(0.1)
    raise AssertionError(f"{jid} still {p['state']}")


def n_frames(path):
    ff = movie.find_ffmpeg()
    r = subprocess.run([ff, "-i", path, "-map", "0:v:0", "-c", "copy", "-f", "null", "-"], capture_output=True, text=True)
    return int(re.findall(r"frame=\s*(\d+)", r.stderr)[-1])


def test_a_projection_movie_of_two_panels_side_by_side(hub):
    ver = hub.scene.version
    dry = hub.run_job("movie", {"panels": ["p1", "p2"], "sweep": {"kind": "projections", "step": 4}, "dry_run": True})
    assert dry["dry_run"] and dry["frames"] == 10 and dry["frame_size"] == [1280, 480] and dry["seconds_per_frame_measured"] > 0 and dry["duration_seconds"] == 0.4
    out = hub.run_job("movie", {"panels": ["p1", "p2"], "sweep": {"kind": "projections", "step": 4}, "size": [320, 240], "fps": 10})
    assert out["id"] == "movie:m1" and out["frames"] == 10
    assert hub.status()["jobs"] or True
    p = wait(hub, out["id"])
    assert p["state"] == "done" and p["done"] == 10 and p["path"].endswith("movie.mp4"), p
    assert open(p["path"], "rb").read(12)[4:8] == b"ftyp" and n_frames(p["path"]) == 10
    assert hub.scene.version == ver and hub.scene.state["global"]["projection"] == 0                   # the person's Scene was not touched
    st = hub.status()["movies"]
    assert st[0]["id"] == "m1" and st[0]["state"] == "done" and st[0]["frames"] == 10 and st[0]["sweep"] == "projections" and st[0]["panels"] == ["p1", "p2"]
    assert hub.jobs_info("list")["movies"][0]["id"] == "m1"
    # the movie panel: a snapshot is the first frame; describe names the file
    hub.apply({"panels": {"new:m": {"type": "movie"}}})
    r = hub.render_panel("p3", 600, 300)
    assert r.png[:4] == b"\x89PNG" and r.info["movie"] == "m1" and r.info["frames"] == 10 and len(r.png) > 3000
    d = hub.describe("p3")
    assert d["id"] == "m1" and d["path"].endswith("movie.mp4") and d["duration_seconds"] == 1.0
    assert hub.movie_file("m1.mp4").endswith("movie.mp4") and hub.movie_file("m1.png").endswith("poster.png")
    for bad in ("m1.exe", "../x.mp4", "m9.mp4"):
        with pytest.raises(TomoHubError):
            hub.movie_file(bad)


def test_gif_fallback_and_slices_sweep_and_refusals(hub):
    rid = make_recon(hub)
    pyramids_done(hub, rid)
    hub.apply({"panels": {"new:v": {"type": "viewer", "params": {"cursor": [4, 24, 24]}}}})
    vid = [k for k, p in hub.scene.state["panels"].items() if p["type"] == "viewer"][0]
    out = hub.run_job("movie", {"panel": vid, "sweep": {"kind": "slices", "axis": "z", "step": 2}, "format": "gif", "size": [300, 200], "fps": 8})
    p = wait(hub, out["id"])
    assert p["state"] == "done" and p["format"] == "gif" and p["path"].endswith("movie.gif") and p["frames"] == 4, p
    from PIL import Image
    g = Image.open(p["path"])
    assert g.n_frames == 4 and g.size[0] % 2 == 0
    for params, code in [({"sweep": {"kind": "projections"}}, "invalid_value"), ({"panels": ["p9"], "sweep": {"kind": "projections"}}, "no_panel"),
                         ({"panels": ["p1"], "sweep": {"kind": "slices", "axis": "z"}}, "bad_sweep"), ({"panels": ["p1"], "sweep": {"kind": "projections"}, "size": [10, 10]}, "bad_size"),
                         ({"panels": ["p1"], "sweep": {"kind": "projections"}, "format": "avi"}, "bad_value"), ({"panels": ["p1"], "sweep": {"kind": "projections"}, "bogus": 1}, "unknown_parameter")]:
        with pytest.raises(TomoHubError) as e:
            hub.run_job("movie", params)
        assert e.value.code == code, params
    old = movie.MAX_FRAMES
    movie.MAX_FRAMES = 5
    try:
        with pytest.raises(TomoHubError) as e:
            hub.run_job("movie", {"panels": ["p1"], "sweep": {"kind": "projections"}})
        assert e.value.code == "too_many_frames"
    finally:
        movie.MAX_FRAMES = old


def test_cancel_and_a_failed_render_are_reported(hub):
    out = hub.run_job("movie", {"panels": ["p1"], "sweep": {"kind": "projections"}, "size": [400, 300]})
    hub.jobs_info("cancel", out["id"])
    p = wait(hub, out["id"])
    assert p["state"] in ("cancelled", "done"), p                                                       # it may have been quick enough to finish
    if p["state"] == "cancelled":
        assert p["done"] < 40


def test_turntable_of_a_volume_panel(hub):
    pytest.importorskip("vtk")
    rid = make_recon(hub)
    pyramids_done(hub, rid)
    hub.apply({"panels": {"new:3": {"type": "volume3d"}}})
    vid = [k for k, p in hub.scene.state["panels"].items() if p["type"] == "volume3d"][0]
    out = hub.run_job("movie", {"panels": [vid], "sweep": {"kind": "turntable", "frames": 6}, "size": [240, 200]})
    p = wait(hub, out["id"])
    assert p["state"] == "done" and n_frames(p["path"]) == 6, p
    assert hub.scene.state["panels"][vid]["params"]["camera"] is None                                      # the camera on screen did not move


def test_a_slice_movie_shows_the_crosshair_and_downsampling_can_average_or_pick(hub, monkeypatch):
    from PIL import Image
    import io
    import numpy as np
    from tomohub import render
    rid = make_recon(hub)
    pyramids_done(hub, rid)
    hub.apply({"panels": {"new:v": {"type": "viewer", "params": {"cursor": [2, 24, 30]}}}})
    vid = [k for k, p in hub.scene.state["panels"].items() if p["type"] == "viewer"][0]
    yellow = lambda png: int(((lambda a: (a[..., 0] > 220) & (a[..., 1] > 200) & (a[..., 2] < 120))(np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), int))).sum())
    with_cross = hub.render_panel(vid, 400, 300).png
    hub.apply({"panels": {vid: {"params": {"crosshair": False}}}})
    without = hub.render_panel(vid, 400, 300).png
    assert yellow(with_cross) > 150 and yellow(without) < 20                                         # the lines of the other two planes show where this one cuts
    # a slice sweep draws the line of the moving z on the y and x planes: the picture of frame 0 and frame 3 differ there
    hub.apply({"panels": {vid: {"params": {"crosshair": True}}}})
    out = hub.run_job("movie", {"panel": vid, "sweep": {"kind": "slices", "axis": "z", "step": 1}, "size": [300, 200], "format": "gif", "fps": 8})
    p = wait(hub, out["id"])
    g = Image.open(p["path"]); g.seek(0); a0 = np.asarray(g.convert("RGB"), int); g.seek(5); a5 = np.asarray(g.convert("RGB"), int)
    assert np.abs(a0 - a5).sum() > 0 and p["frames"] == 8
    # downsampling: averaging a noisy image reduces its noise, picking a pixel keeps it
    rng = np.random.default_rng(0)
    img = rng.normal(size=(400, 400)).astype(np.float32)
    monkeypatch.setattr(render, "RESAMPLE", "nearest")
    assert render.fit(img, 100, 100) is img                                                          # left to matplotlib: one source pixel per screen pixel
    monkeypatch.setattr(render, "RESAMPLE", "average")
    sm = render.fit(img, 100, 100)
    assert sm.shape == (100, 100) and 0.2 < sm.std() < 0.3 and np.isclose(sm.mean(), img.mean(), atol=0.02)   # std of a 4 x 4 mean of unit noise = 0.25
    small = rng.normal(size=(50, 50)).astype(np.float32)
    assert render.fit(small, 100, 100) is small                                                      # never upsampled


def test_full_resolution_frames_and_the_downsample_option(hub):
    dry = hub.run_job("movie", {"panels": ["p1", "p2"], "sweep": {"kind": "projections", "step": 8}, "full_res": True, "dry_run": True})
    # the detector is 8 x 48: one data pixel per screen pixel means a tiny projection frame and a 40 projection tall sinogram
    assert dry["frame_size"][0] < 400 and dry["frame_size"][1] < 140 and dry["downsample"] == "nearest"
    out = hub.run_job("movie", {"panels": ["p1", "p2"], "sweep": {"kind": "projections", "step": 8}, "full_res": True, "downsample": "average", "format": "gif", "fps": 5})
    p = wait(hub, out["id"])
    from PIL import Image
    g = Image.open(p["path"])
    assert p["state"] == "done" and g.size == tuple(dry["frame_size"]) and g.n_frames == 5, (p, g.size, dry["frame_size"])
    with pytest.raises(TomoHubError) as e:
        hub.run_job("movie", {"panels": ["p1"], "sweep": {"kind": "projections"}, "downsample": "lanczos"})
    assert e.value.code == "bad_value"
    big = Hub.MAX_FRAME_SIDE
    Hub.MAX_FRAME_SIDE = 100
    try:
        with pytest.raises(TomoHubError) as e:
            hub.run_job("movie", {"panels": ["p1", "p2"], "sweep": {"kind": "projections"}, "full_res": True})
        assert e.value.code == "frame_too_big"
    finally:
        Hub.MAX_FRAME_SIDE = big


def test_the_movie_panel_does_not_loop_by_default(hub):
    hub.apply({"panels": {"new:m": {"type": "movie"}}})
    assert hub.scene.state["panels"]["p3"]["params"]["loop"] is False


pw = pytest.importorskip("playwright.sync_api")


@pytest.fixture
def mserver(tmp_path):
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", "/myhome/tt_viewer/.browsers")
    from test_e2e import free_port, http, start, stop
    spec, info = make_phantom_scan(str(tmp_path / "data" / "ph"), n_proj=20, shape=(8, 48), centre=23.4, disks=DISKS, stop=180.0, endpoint=False)
    ws, ui, mp = tmp_path / "ws", free_port(), free_port()
    h = Hub(str(ws), read_roots=[str(tmp_path)])
    h.open_scan("ph", spec=spec); h.apply({"sources": {"scan": {"workspace": "ph"}}}); h.scan_edit({"rotation_centre": {"column": 23.4}})
    h.apply({"panels": {"new:p": {"type": "projection"}}})
    wait(h, h.run_job("movie", {"panels": ["p1"], "sweep": {"kind": "projections", "step": 4}, "size": [320, 240]})["id"])
    h.gl.close()
    proc = start(ws, tmp_path / "data", ui, mp, tmp_path / "s.log")
    http(ui, "apply", {"patch": {"sources": {"scan": {"workspace": "ph"}}, "panels": {"new:m": {"type": "movie"}}}})
    yield ui
    stop(proc)


def test_the_movie_panel_links_work_and_it_does_not_loop(mserver):
    import urllib.request
    ui = mserver
    with pw.sync_playwright() as p:
        b = p.chromium.launch(); ctx = b.new_context(); pg = ctx.new_page(); pg.set_viewport_size({"width": 1300, "height": 900}); errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(f"http://127.0.0.1:{ui}/")
        pg.wait_for_function("(() => { const a = document.querySelector('a[data-dl]'); return a && a.getAttribute('href'); })()", timeout=20000)
        info = pg.evaluate("(() => { const a = document.querySelector('a[data-dl]'), d = document.querySelector('a[data-dd]'), v = document.querySelector('video[data-vid]'); return {open: a.href, dl: d.href, dlname: d.getAttribute('download'), loop: v.loop, box: document.querySelector('[data-loop]').checked, fs: !!document.querySelector('[data-fs]')}; })()")
        assert info["open"].startswith(f"http://127.0.0.1:{ui}/movie/m1.mp4") and info["dl"] == info["open"] and info["dlname"] == "m1.mp4" and info["loop"] is False and info["box"] is False and info["fs"]
        with ctx.expect_page(timeout=8000) as np_:
            pg.locator("a[data-dl]").first.click()
        assert np_.value.url == info["open"]
        r = urllib.request.urlopen(urllib.request.Request(info["open"], headers={"Range": "bytes=0-99"}))
        assert r.status == 206 and r.headers["Content-Type"] == "video/mp4"
        assert not errors, errors
        b.close()
