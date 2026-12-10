"""Slice viewer: the pyramid, the 16-bit tiles, the endpoints, and the browser component."""
import glob
import json
import os
import time

import numpy as np
import pytest

from tomohub import pyramid, recons
from tomohub.hub import Hub
from tomohub.synthetic import make_tiff_scan

pw = pytest.importorskip("playwright.sync_api")
os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", "/myhome/tt_viewer/.browsers")


def fake_recon(ws_root, shape=(20, 150, 170), rid="r1"):
    """A finished Reconstruction on disk (what the worker leaves): a smooth blob plus a z gradient, known values."""
    rd = recons.recon_dir(ws_root, rid); os.makedirs(rd, exist_ok=True)
    z, y, x = np.mgrid[:shape[0], :shape[1], :shape[2]]
    vol = (np.exp(-(((y - 70) ** 2 + (x - 90) ** 2) / 800.0)) * (1 + z / shape[0])).astype("float32")
    np.save(os.path.join(rd, "volume.npy"), vol)
    recons.write_json(os.path.join(rd, "recipe.json"), {"dtype": "float32", "centre": 1.0})
    recons.write_json(os.path.join(rd, "status.json"), {"state": "done", "done_rows": shape[0], "total_rows": shape[0]})
    recons.write_json(os.path.join(rd, "meta.json"), {"shape": list(shape), "range": [0.0, 2.0]})
    return vol


def test_pyramid_levels_are_exact_block_means_and_stop_at_one_tile(tmp_path):
    vol = fake_recon(str(tmp_path / "ws"), shape=(10, 301, 517))
    rd = recons.recon_dir(str(tmp_path / "ws"), "r1")
    m = pyramid.build(rd)
    assert [l["shape"] for l in m["levels"]] == [[10, 301, 517], [5, 151, 259], [3, 76, 130]] and m["state"] == "done" and m["qlo"] < m["qhi"]
    L1 = np.load(rd + "/pyramid/L1.npy")
    assert np.allclose(L1[:, :-1, :-1], vol[:, :300, :516].reshape(5, 2, 150, 2, 258, 2).mean(axis=(1, 3, 5)), atol=1e-6)
    assert np.allclose(pyramid.build(rd)["done_levels"], [0, 1, 2])                      # a second call keeps the finished levels


def test_tiles_are_quantised_planes_with_the_right_geometry(tmp_path):
    vol = fake_recon(str(tmp_path / "ws"), shape=(12, 300, 400))
    rd = recons.recon_dir(str(tmp_path / "ws"), "r1"); m = pyramid.build(rd)
    qlo, qhi = m["qlo"], m["qhi"]
    for axis, idx, tx, ty, ref in (("z", 5, 1, 1, vol[5, 256:300, 256:400]), ("y", 100, 0, 0, vol[:, 100, 0:256]), ("x", 399, 1, 0, vol[:, 256:300, 399 - 399 + 399 - 0] if False else vol[:, 256:300, 399])):
        if axis == "x":
            idx = 399
        t = pyramid.tile_u16(vol, axis, idx, tx, ty, qlo, qhi)
        back = qlo + t.astype(np.float32) * (qhi - qlo) / 65535
        assert t.dtype == np.uint16 and t.shape == ref.shape and np.abs(back - ref).max() < (qhi - qlo) / 65535 + 1e-6, axis
    with pytest.raises(IndexError):
        pyramid.tile_u16(vol, "z", 0, 9, 9, qlo, qhi)


def test_x_cache_gives_identical_tiles_and_is_skipped_for_small_volumes(tmp_path, monkeypatch):
    monkeypatch.setenv("TOMOHUB_CACHE_DIR", str(tmp_path / "cache"))
    vol = fake_recon(str(tmp_path / "ws"), shape=(12, 300, 400))
    rd = recons.recon_dir(str(tmp_path / "ws"), "r1"); m = pyramid.build(rd)
    assert pyramid.build_x_cache(rd) is None                                                   # below the threshold: not needed
    path = pyramid.build_x_cache(rd, min_voxels=1)
    assert path.startswith(str(tmp_path / "cache")) and np.load(path).shape == (400, 12, 300) and pyramid.build_x_cache(rd, min_voxels=1) == path
    c = np.load(path, mmap_mode="r")
    for idx, tx, ty in ((0, 0, 0), (377, 1, 0), (399, 0, 0)):
        assert np.array_equal(pyramid.tile_u16_xcache(c, idx, tx, ty, m["qlo"], m["qhi"]), pyramid.tile_u16(vol, "x", idx, tx, ty, m["qlo"], m["qhi"]))


def test_hub_serves_meta_and_tiles_and_starts_the_pyramid_builder(tmp_path):
    spec, info = make_tiff_scan(str(tmp_path / "scan"), n_proj=20)
    h = Hub(workspace_root=str(tmp_path / "ws"), scene_path=str(tmp_path / "scene.json"), read_roots=[str(tmp_path)])
    h.open_scan("demo", spec=spec); h.apply({"sources": {"scan": {"workspace": "demo"}}})
    ws = h.scan.workspace.root
    vol = fake_recon(ws)
    m = h.volume_meta()
    assert isinstance(h.status()["jobs"], list)                                                    # status() works while a pyramid builder runs (it once crashed on the builder's key)
    assert m["recon"] == "r1" and m["shape"] == [20, 150, 170] and m["pyramid"]["state"] in ("building", "done")
    for _ in range(100):                                                                   # the builder runs in a worker process
        m = h.volume_meta()
        if m["pyramid"]["state"] == "done":
            break
        time.sleep(0.1)
    assert m["pyramid"]["state"] == "done" and m["pyramid"]["levels"][-1]["shape"][1] <= 256
    t0 = h.tile("r1", "z", 7, 0, 0, 0)
    assert t0.shape == (150, 170) and t0.dtype == np.uint16
    q = m["pyramid"]
    assert abs(q["qlo"] + float(t0[70, 90]) * (q["qhi"] - q["qlo"]) / 65535 - vol[7, 70, 90]) < 1e-3
    from tomohub.errors import TomoHubError
    with pytest.raises(TomoHubError) as e:
        h.tile("r1", "z", 7, 5, 0, 0)
    assert e.value.code == "level_not_ready"
    # the agent's Snapshot of the viewer: the three planes stacked, with the cursor in the title
    h.apply({"panels": {"new:v": {"type": "viewer", "params": {"cursor": [3, 60, 80]}}}})
    r = h.render_panel("p1", 500, 400)
    assert r.size[0] == 500 and r.info["cursor"] == [3, 60, 80]
    d = h.describe("p1")
    assert d["cursor"] == [3, 60, 80] and d["shape"] == [20, 150, 170] and set(d["planes"]) == {"z", "y", "x"}


def test_viewer_params_are_validated(tmp_path):
    from tomohub.errors import TomoHubError
    from tomohub.scene import Scene
    s = Scene(str(tmp_path / "s.json"), limits={})
    s.apply({"panels": {"new:v": {"type": "viewer", "params": {"cursor": [1, 2, 3], "views": {"z": [2.0, 10, 20]}}}}})
    assert s.state["panels"]["p1"]["params"]["views"] == {"z": [2.0, 10.0, 20.0]}
    for bad in ({"cursor": [1, 2]}, {"cursor": [1, -2, 3]}, {"views": {"w": [1, 0, 0]}}, {"views": {"z": [0, 0, 0]}}):
        with pytest.raises(TomoHubError):
            s.apply({"panels": {"p1": {"params": bad}}})


@pytest.fixture
def vserver(tmp_path):
    from test_e2e import free_port, http, start, stop
    spec, info = make_tiff_scan(str(tmp_path / "data" / "scan"), n_proj=20)
    ws, ui, mp = tmp_path / "ws", free_port(), free_port()
    proc = start(ws, tmp_path / "data", ui, mp, tmp_path / "s.log")
    h = Hub(str(ws), read_roots=[str(tmp_path)]); h.open_scan("demo", spec=spec)
    vol = fake_recon(os.path.join(str(ws), "demo"), shape=(20, 150, 340))
    pyramid.build(recons.recon_dir(os.path.join(str(ws), "demo"), "r1"))
    http(ui, "apply", {"patch": {"sources": {"scan": {"workspace": "demo"}}, "panels": {"new:v": {"type": "viewer"}}}})
    yield ui, vol
    stop(proc)


def test_viewer_draws_zooms_pans_and_moves_the_crosshair(vserver):
    from test_e2e import http
    ui, vol = vserver
    with pw.sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1400, "height": 1000}); errors = []
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None); pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(f"http://127.0.0.1:{ui}/")
        pg.wait_for_selector("canvas[data-vc='p1:z']", timeout=15000)
        # tiles arrive and are drawn: the canvas is no longer the flat background
        def lit(plane):
            return pg.evaluate("""(plane) => { const c = document.querySelector(`canvas[data-vc='p1:${plane}']`), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                let n = 0; for (let i = 0; i < d.length; i += 4 * 97) if (d[i] > 90) n++; return n; }""", plane)
        pg.wait_for_function("(() => { const c = document.querySelector(\"canvas[data-vc='p1:z']\"); const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; for (let i = 0; i < d.length; i += 4 * 97) if (d[i] > 90) return true; return false; })()", timeout=20000)
        assert lit("z") > 5
        # the coronal and sagittal canvases split the axial plane height (the thin y plane, 20 rows x 340 columns, is centred in its canvas)
        hz, hy = pg.evaluate("document.querySelector(\"canvas[data-vc='p1:z']\").getBoundingClientRect().height"), pg.evaluate("document.querySelector(\"canvas[data-vc='p1:y']\").getBoundingClientRect().height")
        assert 0.4 * hz < hy <= 0.5 * hz
        # clicking sets the crosshair, committed after a moment
        box = pg.locator("canvas[data-vc='p1:z']").bounding_box()
        pg.mouse.click(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.25)
        time.sleep(1.2)
        cur = json.loads(http(ui, "state")[2])["scene"]["panels"]["p1"]["params"]["cursor"]
        assert cur[0] == 10 and abs(cur[1] - 150 * 0.25 * (340 / 340) * 1.0 * (340 / 340)) < 80 and 150 <= cur[2] <= 190, cur            # z unchanged; (y, x) under the pointer
        # wheel zooms the plane (a view is stored), double-click fits again
        pg.mouse.move(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
        pg.keyboard.down("Control"); pg.mouse.wheel(0, -600); pg.keyboard.up("Control"); time.sleep(1.2)
        v = json.loads(http(ui, "state")[2])["scene"]["panels"]["p1"]["params"]["views"]
        assert v and v["z"][0] > 0
        pg.dblclick("canvas[data-vc='p1:z']"); time.sleep(1.0)
        assert json.loads(http(ui, "state")[2])["scene"]["panels"]["p1"]["params"]["views"] is None
        # the slider moves one plane's slice through the volume
        pg.evaluate("(() => { const s = document.querySelector(\"[data-vs='p1:z']\"); s.value = 3; s.dispatchEvent(new Event('input')); s.dispatchEvent(new Event('change')); })()")
        time.sleep(1.0)
        assert json.loads(http(ui, "state")[2])["scene"]["panels"]["p1"]["params"]["cursor"][0] == 3
        assert not errors, errors
        b.close()


def test_every_panel_type_the_page_can_show_is_in_the_add_menu(vserver):
    """Regression: the Slice viewer could be closed and not brought back, because the add menu did not list it."""
    from test_e2e import http
    ui, vol = vserver
    with pw.sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1400, "height": 1000})
        pg.goto(f"http://127.0.0.1:{ui}/")
        pg.wait_for_selector("canvas[data-vc='p1:z']", timeout=15000)
        pg.click("button[data-rm=p1]"); time.sleep(1.0)
        assert not json.loads(http(ui, "state")[2])["scene"]["panels"]
        for typ in ("viewer", "slice", "centre", "projection", "sinogram", "frame_stats", "reproj"):
            pg.select_option("#add", typ if typ != "viewer" else "viewer"); time.sleep(0.6)
        types = sorted(v["type"] for v in json.loads(http(ui, "state")[2])["scene"]["panels"].values())
        assert types == ["centre", "frame_stats", "projection", "reproj", "sinogram", "slice", "viewer"], types
        b.close()


# ---- comparing two Reconstructions
def test_difference_tiles_meta_and_numbers_for_two_reconstructions(tmp_path):
    spec, info = make_tiff_scan(str(tmp_path / "scan"), n_proj=20)
    h = Hub(workspace_root=str(tmp_path / "ws"), scene_path=str(tmp_path / "scene.json"), read_roots=[str(tmp_path)])
    h.open_scan("demo", spec=spec); h.apply({"sources": {"scan": {"workspace": "demo"}}})
    ws = h.scan.workspace.root
    a = fake_recon(ws, rid="r1")
    b0 = fake_recon(ws, rid="r2")
    b = (b0 * 0.9 + 0.05).astype("float32"); np.save(recons.recon_dir(ws, "r2") + "/volume.npy", b)
    fake_recon(ws, shape=(20, 150, 100), rid="r3")                                          # another Grid
    for rid in ("r1", "r2"):
        pyramid.build(recons.recon_dir(ws, rid))
    m = h.volume_meta("r1", "r2", "diff")
    assert m["against"] == "r2" and m["pyramid"]["state"] == "done" and m["range"][0] < 0 < m["range"][1] and abs(m["range"][0]) == m["range"][1]
    t = h.tile_diff("r1", "r2", "z", 7, 0, 0, 0)
    q = m["pyramid"]
    back = q["qlo"] + t.astype(np.float32) * (q["qhi"] - q["qlo"]) / 65535
    assert np.abs(back - (a[7] - b[7])).max() < (q["qhi"] - q["qlo"]) / 65535 + 1e-6
    from tomohub.errors import TomoHubError
    with pytest.raises(TomoHubError) as e:
        h.volume_meta("r1", "r3", "diff")
    assert e.value.code == "grid_mismatch" and "Grid" in e.value.message
    with pytest.raises(TomoHubError) as e:
        h.volume_meta("r1", None, "diff")
    assert e.value.code == "no_against"
    c = h.analyze("compare_recons", params={"a": "r1", "b": "r2"})
    d = a - b
    assert abs(c["rmse_centre_slice_full_resolution"] - float(np.sqrt(np.mean(d[10] ** 2)))) < 1e-6 and c["correlation"] > 0.999 and c["psnr_db_against_a_range"] > 10
    assert abs(c["mean_difference"] - float(d[::2, ::2, ::2].mean())) < 0.02 and len(c["rmse_per_z"]) <= 64
    h.apply({"panels": {"new:v": {"type": "viewer", "params": {"recon": "r1", "display": "diff", "against": "r2", "colormap": "coolwarm"}}}})
    r = h.render_panel("p1", 500, 400)
    assert r.size[0] == 500 and r.range[0] < 0 < r.range[1]
    assert h.status()["reconstructions"][0]["id"] == "r1" and len(h.status()["reconstructions"]) == 3


@pytest.fixture
def vserver2(tmp_path):
    from test_e2e import free_port, http, start, stop
    spec, info = make_tiff_scan(str(tmp_path / "data" / "scan"), n_proj=20)
    ws, ui, mp = tmp_path / "ws", free_port(), free_port()
    proc = start(ws, tmp_path / "data", ui, mp, tmp_path / "s.log")
    h = Hub(str(ws), read_roots=[str(tmp_path)]); h.open_scan("demo", spec=spec)
    wsd = os.path.join(str(ws), "demo")
    a = fake_recon(wsd, shape=(20, 150, 340), rid="r1")
    fake_recon(wsd, shape=(20, 150, 340), rid="r2"); np.save(recons.recon_dir(wsd, "r2") + "/volume.npy", (a * 0.8).astype("float32"))
    for rid in ("r1", "r2"):
        pyramid.build(recons.recon_dir(wsd, rid))
    http(ui, "apply", {"patch": {"sources": {"scan": {"workspace": "demo"}},
                                 "panels": {"new:a": {"type": "viewer", "params": {"recon": "r1"}}, "new:b": {"type": "viewer", "params": {"recon": "r2"}},
                                            "new:c": {"type": "viewer", "params": {"recon": "r1", "display": "diff", "against": "r2", "colormap": "coolwarm"}}}}})
    yield ui, a
    stop(proc)


def test_two_viewers_move_together_and_the_difference_view_shows_the_difference(vserver2):
    from test_e2e import http
    ui, a = vserver2
    with pw.sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1400, "height": 2200}); errors = []
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None); pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(f"http://127.0.0.1:{ui}/")
        lit = "(pid) => { const c = document.querySelector(`canvas[data-vc='${pid}:z']`); const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; for (let i = 0; i < d.length; i += 4 * 97) if (d[i] !== 34 || d[i + 1] !== 34) return true; return false; }"
        for pid in ("p1", "p2", "p3"):
            pg.wait_for_function(f"({lit})('{pid}')", timeout=20000)
        # zoom in the first viewer: the second and the difference viewer follow at once, before anything is saved
        box = pg.locator("canvas[data-vc='p1:z']").bounding_box()
        pg.mouse.move(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5); pg.keyboard.down("Control"); pg.mouse.wheel(0, -500); pg.keyboard.up("Control")
        pg.wait_for_function("window.VW.p2.views.z && window.VW.p3.views.z && window.VW.p2.views.z.scale === window.VW.p1.views.z.scale", timeout=3000)
        # a click in the second viewer moves the crosshair of the first
        box2 = pg.locator("canvas[data-vc='p2:z']").bounding_box()
        pg.mouse.click(box2["x"] + box2["width"] * 0.3, box2["y"] + box2["height"] * 0.3)
        pg.wait_for_function("JSON.stringify(window.VW.p1.cursor) === JSON.stringify(window.VW.p2.cursor) && window.VW.p1.cursor", timeout=3000)
        time.sleep(1.5)
        panels = json.loads(http(ui, "state")[2])["scene"]["panels"]
        assert panels["p1"]["params"]["views"] == panels["p2"]["params"]["views"] == panels["p3"]["params"]["views"] and panels["p1"]["params"]["views"]["z"][0] > 0
        assert panels["p1"]["params"]["cursor"] == panels["p2"]["params"]["cursor"] == panels["p3"]["params"]["cursor"]
        # the "fit" button returns every linked viewer to the full views
        pg.click("button[data-fit=p2]"); time.sleep(1.2)
        panels = json.loads(http(ui, "state")[2])["scene"]["panels"]
        assert all(panels[p]["params"]["views"] is None for p in ("p1", "p2", "p3"))
        assert pg.evaluate("document.getElementById('vmp3').textContent") == ""                       # the difference viewer has no complaint
        assert not errors, errors
        b.close()


def test_panning_is_limited_so_the_plane_cannot_be_lost(vserver2):
    ui, a = vserver2
    with pw.sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1400, "height": 1400})
        pg.goto(f"http://127.0.0.1:{ui}/")
        pg.wait_for_function("window.VW.p1 && window.VW.p1.meta", timeout=15000)
        box = pg.locator("canvas[data-vc='p1:z']").bounding_box()
        pg.mouse.move(box["x"] + 50, box["y"] + 50); pg.mouse.down(); pg.mouse.move(box["x"] + 5000, box["y"] + 3000, steps=5); pg.mouse.up()
        v = pg.evaluate("window.VW.p1.views.z")
        assert 0 <= v["cx"] <= 340 and 0 <= v["cy"] <= 150, v
        b.close()


def test_panels_have_labels_and_an_optional_colour_bar(vserver2):
    from test_e2e import http
    ui, a = vserver2
    with pw.sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1400, "height": 2200}); errors = []
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None); pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(f"http://127.0.0.1:{ui}/")
        pg.wait_for_function("window.VW.p1 && window.VW.p1.meta && window.VW.p3.meta", timeout=15000)
        # automatic labels say what each panel shows
        t1 = pg.evaluate("document.querySelector('[data-title=p1]').textContent"); t3 = pg.evaluate("document.querySelector('[data-title=p3]').textContent")
        assert "p1" in t1 and "r1" in t1 and "p3" in t3 and "r1" in t3 and "r2" in t3 and "difference" in t3, (t1, t3)
        # a person's label: double-click the title, answer the prompt
        pg.once("dialog", lambda d: d.accept("centre 1009.2"))
        pg.dblclick("[data-title=p1]"); time.sleep(1.0)
        assert json.loads(http(ui, "state")[2])["scene"]["panels"]["p1"]["label"] == "centre 1009.2"
        assert "centre 1009.2" in pg.evaluate("document.querySelector('[data-title=p1]').textContent")
        # the colour bar is off until its checkbox is on, then it shows the range's scale
        assert pg.evaluate("getComputedStyle(document.querySelector('[data-cbar=p1]')).display") == "none"
        pg.check("[data-cb=p1]"); time.sleep(1.0)
        assert pg.evaluate("getComputedStyle(document.querySelector('[data-cbar=p1]')).display") == "block"
        lit = pg.evaluate("(() => { const c = document.querySelector('[data-cbar=p1]'), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let n = 0; for (let i = 3; i < d.length; i += 4 * 17) if (d[i] > 0) n++; return n; })()")
        assert lit > 20
        pg.uncheck("[data-cb=p1]"); time.sleep(0.8)
        assert pg.evaluate("getComputedStyle(document.querySelector('[data-cbar=p1]')).display") == "none"
        assert not errors, errors
        b.close()


def test_every_zoomable_panel_uses_the_same_wheel_rule():
    """One helper decides: a plain wheel never zooms (it scrolls the page) in any panel; no handler reads deltaY or prevents the default on its own."""
    import re
    from tomohub import web
    handlers = re.findall(r"onwheel = ev => \{[^\n]*", web.PAGE)
    assert len(handlers) == 3 and all("const f = zoomFactor(ev); if (f === null" in h for h in handlers), handlers
    assert "addEventListener('wheel'" not in web.PAGE


def test_a_plain_wheel_over_a_slice_plane_scrolls_the_page_and_ctrl_cmd_or_pinch_zoom(tmp_path):
    import os
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", "/myhome/tt_viewer/.browsers")
    from test_3d import pw
    from test_e2e import free_port, http, start, stop
    ws, ui, mp = tmp_path / "ws", free_port(), free_port()
    h = Hub(str(ws), read_roots=[str(tmp_path)])
    np.save(tmp_path / "v.npy", np.random.default_rng(0).random((24, 64, 64)).astype(np.float32))
    rid = h.import_volume("rv", str(tmp_path / "v.npy"))["id"]
    for _ in range(300):
        if h.jobs_info("poll", rid)["state"] == "done" and h.volume_meta(rid)["pyramid"]["state"] == "done":
            break
        time.sleep(0.1)
    proc = start(ws, tmp_path, ui, mp, tmp_path / "s.log")
    try:
        http(ui, "apply", {"patch": {"sources": {"scan": {"workspace": "rv"}}, "panels": {"new:a": {"type": "viewer", "grid": {"row": 0, "col": 0, "w": 2, "h": 1}, "params": {"recon": rid}}}}})
        with pw.sync_playwright() as p:
            pg = p.chromium.launch().new_page(viewport={"width": 1300, "height": 500})
            pg.add_init_script("localStorage.setItem('tomohub.pinTop', '0')")        # these scroll a panel to the top of the window: the pinned top bar would cover it
            pg.goto(f"http://127.0.0.1:{ui}/")
            pg.wait_for_function("document.querySelectorAll('[data-vc]').length >= 3", timeout=30000)
            time.sleep(1.5)
            views = lambda: json.loads(http(ui, "state")[2])["scene"]["panels"]["p1"]["params"]["views"]
            pg.evaluate("document.querySelector(\"canvas[data-vc='p1:z']\").scrollIntoView({block: 'start'})"); time.sleep(0.3)
            box = pg.evaluate("(() => { const r = document.querySelector(\"canvas[data-vc='p1:z']\").getBoundingClientRect(); return [r.left + r.width / 2, r.top + 150]; })()")
            s0 = pg.evaluate("window.scrollY")
            pg.mouse.move(*box); pg.mouse.wheel(0, 120); time.sleep(1.2)
            assert views() is None and pg.evaluate("window.scrollY") > s0                          # no zoom, the page moved
            for key, delta in (("Control", -300), ("Meta", -300), ("Control", -8)):               # wheel notch with Ctrl or Cmd, and a pinch step
                pg.evaluate("document.querySelector(\"canvas[data-vc='p1:z']\").scrollIntoView({block: 'start'})"); time.sleep(0.3)
                before, s1 = (views() or {}).get("z", [0])[0], pg.evaluate("window.scrollY")
                pg.keyboard.down(key); pg.mouse.move(*box); pg.mouse.wheel(0, delta); pg.keyboard.up(key); time.sleep(1.3)
                assert views()["z"][0] > before and pg.evaluate("window.scrollY") == s1, (key, delta, before, views())
    finally:
        stop(proc)


def test_an_x_copy_of_a_volume_that_has_changed_is_not_used_and_killed_builds_are_cleared(tmp_path, monkeypatch):
    monkeypatch.setenv("TOMOHUB_CACHE_DIR", str(tmp_path / "cache"))
    fake_recon(str(tmp_path / "ws"), shape=(12, 30, 40))
    rd = recons.recon_dir(str(tmp_path / "ws"), "r1")
    path = pyramid.build_x_cache(rd, min_voxels=1)
    assert pyramid.x_cache_ready(rd) == path
    np.save(os.path.join(rd, "volume.npy"), np.ones((12, 30, 40), np.float32))                 # rewritten (a resumed reconstruction, a re-made workspace)
    assert pyramid.x_cache_ready(rd) is None
    left = path + ".999999999.tmp"
    open(left, "w").write("half a volume")
    assert pyramid.build_x_cache(rd, min_voxels=1) == path and not os.path.exists(left)
    assert np.load(path).mean() == 1.0 and pyramid.x_cache_ready(rd) == path
    # a local disk too full for it: no copy, no half-written file
    os.remove(path)
    monkeypatch.setattr(pyramid.shutil, "disk_usage", lambda d: type("U", (), {"free": 1000})())
    assert pyramid.build_x_cache(rd, min_voxels=1) is None and not os.path.exists(path) and not glob.glob(path + "*.tmp")


def test_a_node_without_the_x_copy_builds_it_when_the_volume_is_used(tmp_path, monkeypatch):
    spec, info = make_tiff_scan(str(tmp_path / "scan"), n_proj=20)
    h = Hub(workspace_root=str(tmp_path / "ws"), scene_path=str(tmp_path / "scene.json"), read_roots=[str(tmp_path)])
    h.open_scan("demo", spec=spec); h.apply({"sources": {"scan": {"workspace": "demo"}}})
    ws = h.scan.workspace.root
    vol = fake_recon(ws)
    rd = recons.recon_dir(ws, "r1")
    m = pyramid.build(rd)                                                                      # a finished volume with its levels, as another pod left it
    monkeypatch.setenv("TOMOHUB_CACHE_DIR", str(tmp_path / "new_pod"))
    monkeypatch.setattr(pyramid, "X_CACHE_MIN_VOXELS", 1)
    before = open(os.path.join(rd, "pyramid", "pyramid.json")).read()
    assert pyramid.x_cache_ready(rd) is None
    x = vol.shape[2] - 3
    want = pyramid.tile_u16(vol, "x", x, 0, 0, m["qlo"], m["qhi"])
    assert np.array_equal(h.tile("r1", "x", x, 0, 0, 0), want)                                  # served from the volume meanwhile, and the copy is started
    h.procs[(ws, "r1", "xcache")].wait(60)
    assert pyramid.x_cache_ready(rd)
    assert np.array_equal(h.tile("r1", "x", x, 0, 0, 0), want)                                  # now from the copy, the same numbers
    assert open(os.path.join(rd, "pyramid", "pyramid.json")).read() == before                  # nothing about this node's disk is written next to the volume
    # opening the volume is enough to start it too, and a version that gave no copy is not started again and again
    os.remove(pyramid.x_cache_ready(rd))
    first = h.procs[(ws, "r1", "xcache")]
    h.volume_meta("r1")
    assert h.procs[(ws, "r1", "xcache")] is first
    os.utime(os.path.join(rd, "volume.npy"), ns=(1, 1))
    h.volume_meta("r1")
    assert h.procs[(ws, "r1", "xcache")] is not first
    h.procs[(ws, "r1", "xcache")].wait(60)
