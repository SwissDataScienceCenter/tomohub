"""M5c: the 3D panels (Ortho view, Volume panel) through the render worker. Needs `vtk` (or `vtk-osmesa` on a machine without a GPU) in the interpreter that runs the worker."""
import io
import os
import time

import numpy as np
import pytest
from PIL import Image

from tomohub import scene
from tomohub.errors import TomoHubError
from tomohub.hub import Hub
from tomohub.synthetic import make_phantom_scan
from test_compare_extras import DISKS, make_recon, pyramids_done, wait

vtk = pytest.importorskip("vtk")


def px(r):
    return np.asarray(Image.open(io.BytesIO(r.png)).convert("RGB"), int)


@pytest.fixture
def hub(tmp_path):
    spec, info = make_phantom_scan(str(tmp_path / "ph"), n_proj=120, shape=(40, 96), centre=47.4, disks=DISKS, stop=180.0, endpoint=False)
    h = Hub(workspace_root=str(tmp_path / "ws"), scene_path=str(tmp_path / "scene.json"), read_roots=[str(tmp_path)])
    h.open_scan("ph", spec=spec)
    h.apply({"sources": {"scan": {"workspace": "ph"}}})
    h.scan_edit({"rotation_centre": {"column": 47.4}})
    rid = make_recon(h)
    pyramids_done(h, rid)
    yield h
    h.gl.close()


def test_camera_spec_validation():
    sp = scene.PANEL_SPECS["volume3d"]["camera"]
    assert sp.check({"azimuth": 190, "elevation": 120, "zoom": 2}) == {"azimuth": -170.0, "elevation": 89.0, "zoom": 2.0}
    for bad in ({"roll": 1}, {"zoom": 0}, {"azimuth": "x"}, [1, 2]):
        with pytest.raises(ValueError):
            sp.check(bad)


def test_ortho_and_volume_render_and_react_to_their_parameters(hub):
    hub.apply({"panels": {"new:v": {"type": "viewer", "params": {"cursor": [20, 40, 50]}}, "new:o": {"type": "ortho", "params": {"viewer": "p1"}},
                          "new:3": {"type": "volume3d"}, "new:i": {"type": "volume3d", "params": {"mode": "iso"}}}})
    base = {pid: hub.render_panel(pid, 400, 300) for pid in ("p2", "p3", "p4")}
    for pid, r in base.items():
        a = px(r)
        assert r.png[:4] == b"\x89PNG" and a.shape == (300, 400, 3) and a.std() > 10, pid            # a drawn scene, not the message figure or a blank
        assert r.info["level"] == 0 and r.info["shape"] == [40, 96, 96]
    # the cursor of the linked viewer moves the planes; the camera turns the view
    hub.apply({"panels": {"p1": {"params": {"cursor": [5, 20, 20]}}}})
    assert np.abs(px(hub.render_panel("p2", 400, 300)) - px(base["p2"])).mean() > 1
    hub.apply({"panels": {"p3": {"params": {"camera": {"azimuth": 120, "elevation": 40}}}}})
    assert np.abs(px(hub.render_panel("p3", 400, 300)) - px(base["p3"])).mean() > 1
    hub.apply({"panels": {"p4": {"params": {"levels": [0.01, 0.04], "opacity": 0.5}}}})
    assert np.abs(px(hub.render_panel("p4", 400, 300)) - px(base["p4"])).mean() > 0.5
    # the part of each plane visible in the viewer is outlined: a yellow outline appears
    before = px(hub.render_panel("p2", 400, 300))
    hub.apply({"panels": {"p1": {"params": {"visible": {"z": [10, 10, 60, 60], "y": [10, 5, 60, 30], "x": [10, 5, 60, 30]}}}}})
    after = px(hub.render_panel("p2", 400, 300))
    yellow = lambda a: int(((a[..., 0] > 200) & (a[..., 1] > 180) & (a[..., 2] < 120)).sum())
    assert yellow(after) > yellow(before) + 30
    # a camera override (a drag in progress) changes the picture without touching the Scene
    ver = hub.scene.version
    r = hub.render_panel("p3", 400, 300, override={"camera": {"azimuth": -60, "elevation": 10, "zoom": 1}})
    assert hub.scene.version == ver and np.abs(px(r) - px(base["p3"])).mean() > 1


def test_max_side_picks_a_pyramid_level_and_describe_names_the_renderer(hub):
    hub.apply({"panels": {"new:3": {"type": "volume3d", "params": {"max_side": 64}}}})
    r = hub.render_panel("p1", 300, 240)
    assert r.info["level"] == 1 and r.info["shape"] == [20, 48, 48] and px(r).std() > 5
    d = hub.describe("p1")
    assert d["renderer"]["window"] and d["renderer"]["vtk"] and d["max_side_default"] in (256, 512)
    hub.apply({"panels": {"p1": {"params": {"max_side": 33}}}})
    r = hub.render_panel("p1", 300, 240)
    assert r.info["level"] == 2                                                                  # 10 x 24 x 24
    with pytest.raises(TomoHubError):
        hub.apply({"panels": {"p1": {"params": {"max_side": 8}}}})                                # below the allowed 32


def test_a_machine_without_vtk_gets_a_structured_error_and_the_panel_says_so(hub, monkeypatch):
    hub.gl.close()
    monkeypatch.setenv("TOMOHUB_3D_PYTHON", "/usr/bin/python3")                                  # no tomohub, no vtk there
    with pytest.raises(TomoHubError) as e:
        hub.gl.request({"op": "hello"})
    assert e.value.code == "render3d_unavailable" and "vtk" in e.value.hint
    hub.apply({"panels": {"new:3": {"type": "volume3d"}}})
    r = hub.render_panel("p1", 400, 300)
    assert r.png[:4] == b"\x89PNG"
    monkeypatch.delenv("TOMOHUB_3D_PYTHON")
    assert px(hub.render_panel("p1", 400, 300)).std() > 5                                        # and it recovers once a good interpreter is available


def test_the_worker_survives_a_bad_request_and_restarts_after_a_crash(hub):
    with pytest.raises(TomoHubError) as e:
        hub.gl.request({"op": "ortho", "volume": "/nonexistent.npy", "scale": 1, "cursor": [0, 0, 0], "range": [0, 1], "lut": [0] * 768, "size": [64, 64]})
    assert e.value.code == "render3d_failed"
    hub.apply({"panels": {"new:3": {"type": "volume3d"}}})
    assert px(hub.render_panel("p1", 300, 240)).std() > 5
    hub.gl.proc.kill(); hub.gl.proc.wait()
    assert px(hub.render_panel("p1", 300, 240)).std() > 5                                        # restarted by the next request


pw = pytest.importorskip("playwright.sync_api")


@pytest.fixture
def server3d(tmp_path):
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", "/myhome/tt_viewer/.browsers")
    from test_e2e import free_port, http, start, stop
    spec, info = make_phantom_scan(str(tmp_path / "data" / "ph"), n_proj=60, shape=(16, 48), centre=23.4, disks=DISKS, stop=180.0, endpoint=False)
    ws, ui, mp = tmp_path / "ws", free_port(), free_port()
    h = Hub(str(ws), read_roots=[str(tmp_path)])
    h.open_scan("ph", spec=spec); h.apply({"sources": {"scan": {"workspace": "ph"}}}); h.scan_edit({"rotation_centre": {"column": 23.4}})
    rid = make_recon(h); pyramids_done(h, rid)
    proc = start(ws, tmp_path / "data", ui, mp, tmp_path / "s.log")
    http(ui, "apply", {"patch": {"sources": {"scan": {"workspace": "ph"}}, "panels": {"new:v": {"type": "viewer", "params": {"cursor": [8, 24, 24]}},
                                                                                       "new:o": {"type": "ortho", "params": {"viewer": "p1"}}, "new:3": {"type": "volume3d"}}}})
    yield ui
    stop(proc)


def test_the_page_draws_the_3d_panels_itself_and_turning_them_costs_no_request(server3d):
    import json
    from test_e2e import http
    ui = server3d
    with pw.sync_playwright() as p:
        br = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        pg = br.new_page(viewport={"width": 1300, "height": 2000}); errors = []; requests = []
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None); pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.on("request", lambda r: requests.append(r.url))
        pg.goto(f"http://127.0.0.1:{ui}/")
        assert pg.evaluate("!!document.createElement('canvas').getContext('webgl2')"), "headless chromium has no WebGL2: the browser test cannot run"
        pg.wait_for_function("(() => { const a = GL3.p2, b = GL3.p3; return a && a.planes.z && a.planes.y && a.planes.x && b && b.vol; })()", timeout=60000)
        time.sleep(0.5)
        assert "3D orthoslices" in pg.evaluate("document.querySelector('[data-title=p2]').textContent")
        assert "volume rendering" in pg.evaluate("document.querySelector('[data-title=p3]').textContent")
        assert "drawn in the browser" in pg.evaluate("document.querySelector('#gip3').textContent")
        stats = lambda pid: pg.evaluate("""(pid) => { const c = document.querySelector('canvas[data-gl=' + pid + ']'), t = document.createElement('canvas'); t.width = c.width; t.height = c.height;
            const x = t.getContext('2d'); x.drawImage(c, 0, 0); const d = x.getImageData(0, 0, t.width, t.height).data; let n = 0, sum = 0; for (let i = 0; i < d.length; i += 4) { const v = d[i] + d[i + 1] + d[i + 2]; sum += v; if (v > 150) n++; } return [n, sum / (d.length / 4)]; }""", pid)
        s2, s3 = stats("p2"), stats("p3")
        assert s2[0] > 200 and s3[0] > 50, (s2, s3)                                                # something bright was drawn: the planes, the volume
        state = lambda: json.loads(http(ui, "state")[2])["scene"]["panels"]
        assert state()["p3"]["params"]["camera"] is None
        # drag the volume panel: no picture is requested from the server while turning, and the camera is saved at the end
        pg.evaluate("document.querySelector('canvas[data-gl=p3]').scrollIntoView({block: 'center'})")      # clear of the fixed footer
        box = pg.evaluate("(() => { const r = document.querySelector('canvas[data-gl=p3]').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; })()")
        before = stats("p3"); n0 = len(requests)
        pg.mouse.move(box[0] + box[2] * 0.5, box[1] + box[3] * 0.5); pg.mouse.down(); pg.mouse.move(box[0] + box[2] * 0.8, box[1] + box[3] * 0.4, steps=12)
        during = [r for r in requests[n0:] if "/panel/" in r or "vol3d" in r or "oplane" in r]
        pg.mouse.up(); time.sleep(1.5)
        assert not during, during                                                                    # turning the view is a redraw on the GPU, not a request
        assert stats("p3") != before
        cam = state()["p3"]["params"]["camera"]
        assert cam is not None and cam["azimuth"] < 35 and cam["elevation"] < 25, cam               # right = turn about z, up = lower the view
        # iso mode and a changed colormap need no new data for the planes
        http(ui, "apply", {"patch": {"panels": {"p3": {"params": {"mode": "iso"}}}}}); time.sleep(2.6)
        assert stats("p3")[0] > 20
        # zoom the viewer: its window is saved, and the Ortho view follows the viewer's cursor with a plane request only (no picture)
        vb = pg.evaluate("(() => { const r = document.querySelector('[data-vc=\"p1:z\"]').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; })()")
        n1 = len(requests)
        pg.mouse.move(vb[0] + vb[2] / 2, vb[1] + vb[3] / 2); pg.keyboard.down("Control"); pg.mouse.wheel(0, -600); pg.keyboard.up("Control"); time.sleep(1.5)
        vis = state()["p1"]["params"]["visible"]
        assert vis and set(vis) == {"z", "y", "x"} and vis["z"][2] - vis["z"][0] < 48 * 0.9, vis
        assert not [r for r in requests[n1:] if "/panel/p2" in r]
        # the camera group: turning one 3D panel turned the other (saved in the Scene), and live while dragging
        st_ = state()
        assert st_["p2"]["params"]["camera"] == st_["p3"]["params"]["camera"] and st_["p2"]["params"]["camera"] is not None
        box = pg.evaluate("(() => { const r = document.querySelector('canvas[data-gl=p3]').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; })()")
        pg.mouse.move(box[0] + box[2] * 0.5, box[1] + box[3] * 0.5); pg.mouse.down(); pg.mouse.move(box[0] + box[2] * 0.6, box[1] + box[3] * 0.5, steps=6)
        live = pg.evaluate("[GL3.p2.cam.azimuth, GL3.p3.cam.azimuth]")
        pg.mouse.up(); time.sleep(1.0)
        assert abs(live[0] - live[1]) < 1e-6 and abs(live[0] - cam["azimuth"]) > 1, live          # p2 followed p3 before anything was saved
        # the global slice cursor: tick the viewer's box, the header sliders then move it (and the Ortho view that follows the viewer)
        assert pg.evaluate("document.querySelector('#gz').disabled") is False and pg.evaluate("+document.querySelector('#gz').max") == 15
        pg.locator("[data-gcur=p1]").check(); time.sleep(1.0)
        assert state()["p1"]["link"]["cursor"] == "global"
        pg.evaluate("(() => { const e = document.querySelector('#gz'); e.value = 3; e.dispatchEvent(new Event('input')); e.dispatchEvent(new Event('change')); })()"); time.sleep(1.5)
        gs = json.loads(http(ui, "state")[2])["scene"]
        assert gs["global"]["cursor"][0] == 3 and gs["panels"]["p1"]["params"]["cursor"][0] == 3
        assert pg.evaluate("GL3.p2.cur[0]") == 3                                                    # the Ortho view of that viewer follows
        # a viewer's own slider moves the global one
        pg.evaluate("(() => { const e = document.querySelector('[data-vs=\"p1:z\"]'); e.value = 9; e.dispatchEvent(new Event('input')); e.dispatchEvent(new Event('change')); })()"); time.sleep(1.5)
        assert pg.evaluate("+document.querySelector('#gz').value") == 9
        # a slider being dragged moves the Ortho view's frames at once but fetches no plane until the cursor has rested
        before_idx = pg.evaluate("GL3.p2.planes.z.idx")
        n2 = len(requests)
        pg.evaluate("""async () => { const e = document.querySelector('#gz'); for (let v = 1; v <= 14; v++) { e.value = v; e.dispatchEvent(new Event('input')); await new Promise(r => setTimeout(r, 12)); } }""")
        mid = pg.evaluate("[GL3.p2.cur[0], GL3.p2.planes.z.idx]")
        burst = [r for r in requests[n2:] if "oplane" in r]
        assert mid[0] == 14 and mid[1] == before_idx and not burst, (mid, before_idx, burst)           # the frame is at 14, the picture still the old one, nothing requested
        pg.wait_for_function("GL3.p2.planes.z.idx === 14", timeout=8000)
        landed = [r for r in requests[n2:] if "oplane" in r and "axis=z" in r]
        assert len(landed) == 1, landed                                                              # one request when it landed, not one per step
        pg.evaluate("(() => { const e = document.querySelector('#gz'); e.dispatchEvent(new Event('change')); })()"); time.sleep(0.8)
        # opacity: a higher setting is clearly more opaque (brighter volume) than the default
        base = stats("p3")[1]
        http(ui, "apply", {"patch": {"panels": {"p3": {"params": {"mode": "volume", "opacity": 1.0, "threshold": 0.1}}}}}); time.sleep(2.6)             # (the page polls the Scene every 1.5 s)
        hi_op = stats("p3")[1]
        print('opacity stats', base, hi_op)
        http(ui, "apply", {"patch": {"panels": {"p3": {"params": {"opacity": 0.2}}}}}); time.sleep(2.6)
        lo_op = stats("p3")[1]
        assert hi_op > lo_op + 8, (hi_op, lo_op)
        assert not errors, errors
        br.close()
