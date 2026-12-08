"""Moving a 3D view sideways: camera.pan, by Cmd/Ctrl + drag in the page, in the server's pictures too; reset view and a turntable are centred again."""
import io
import json
import time

import numpy as np
import pytest
from PIL import Image

from tomohub import movie, scene
from tomohub.errors import TomoHubError
from test_3d import hub, pw, server3d  # noqa: F401  (fixtures)


def lit(r):
    """Column and row of the middle of what is drawn (not background) in a rendered picture, below the title line."""
    a = np.asarray(Image.open(io.BytesIO(r.png)).convert("RGB"), int)[:-24]
    yy, xx = np.nonzero(np.abs(a - a[0, 0]).sum(-1) > 40)
    return float(xx.mean()), float(yy.mean())


def test_camera_pan_is_validated():
    sp = scene.PANEL_SPECS["volume3d"]["camera"]
    assert sp.clean({"zoom": 2, "pan": [0.5, -9, 0]}, "c")["pan"] == [0.5, -3.0, 0.0]
    assert "pan" not in sp.clean({"zoom": 2, "pan": [0, 0, 0]}, "c") and "pan" not in sp.clean({"zoom": 2, "pan": None}, "c")
    for bad in ([1, 2], "left", [1, 2, float("nan")], [1, True, 0]):
        with pytest.raises(Exception):
            sp.clean({"pan": bad}, "c")


@pytest.mark.parametrize("kind", ["ortho", "volume3d"])
def test_the_server_picture_moves_with_the_pan(hub, kind):
    hub.apply({"panels": {"new:a": {"type": kind, "params": {"camera": {"azimuth": 0, "elevation": 0, "zoom": 1}}}}})
    x0, y0 = lit(hub.render_panel("p1", 400, 300))
    hub.apply({"panels": {"p1": {"params": {"camera": {"pan": [0.4, 0, 0]}}}}})             # looking at a point to the right (+x at azimuth 0): the volume goes left
    x1, y1 = lit(hub.render_panel("p1", 400, 300))
    assert x1 < x0 - 30 and abs(y1 - y0) < 8, (x0, y0, x1, y1)
    hub.apply({"panels": {"p1": {"params": {"camera": {"pan": [0, 0, 0.4]}}}}})             # looking higher: the volume goes down
    x2, y2 = lit(hub.render_panel("p1", 400, 300))
    assert y2 > y0 + 30 and abs(x2 - x0) < 8, (x0, y0, x2, y2)


def test_a_turntable_is_centred_unless_the_sweep_says_otherwise():
    panels = {"p1": {"type": "volume3d", "params": {"camera": {"azimuth": 1, "elevation": 2, "zoom": 3, "pan": [1, 0, 0]}}}}
    cams = [f["panels"]["p1"]["params"]["camera"] for f in movie.plan({"kind": "turntable", "frames": 4}, panels, 0, {})]
    assert all(c["pan"] is None for c in cams)
    assert movie.plan({"kind": "turntable", "frames": 4, "pan": [0.2, 0, 0]}, panels, 0, {})[0]["panels"]["p1"]["params"]["camera"]["pan"] == [0.2, 0, 0]


@pytest.mark.parametrize("key", ["Meta", "Control"])
def test_cmd_or_ctrl_drag_moves_every_3d_view_sideways_and_reset_centres_it(server3d, key):
    from test_e2e import http
    ui = server3d
    with pw.sync_playwright() as p:
        br = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        pg = br.new_page(viewport={"width": 1300, "height": 2000}); errors = []; requests = []
        pg.on("pageerror", lambda e: errors.append(str(e))); pg.on("request", lambda r: requests.append(r.url))
        pg.goto(f"http://127.0.0.1:{ui}/")
        pg.wait_for_function("(() => { const a = GL3.p2, b = GL3.p3; return a && a.planes.z && a.planes.y && a.planes.x && b && b.vol; })()", timeout=60000)
        time.sleep(0.8)
        cam = lambda pid: json.loads(http(ui, "state")[2])["scene"]["panels"][pid]["params"]["camera"]
        middle = lambda pid: pg.evaluate("""(pid) => { const c = document.querySelector('canvas[data-gl=' + pid + ']'), t = document.createElement('canvas'); t.width = c.width; t.height = c.height;
            const x = t.getContext('2d'); x.drawImage(c, 0, 0); const d = x.getImageData(0, 0, t.width, t.height).data; let n = 0, sx = 0, sy = 0;
            for (let i = 0; i < d.length; i += 4) if (Math.abs(d[i] - d[0]) + Math.abs(d[i + 1] - d[1]) + Math.abs(d[i + 2] - d[2]) > 40) { n++; sx += (i / 4) % t.width; sy += Math.floor(i / 4 / t.width); }
            return [sx / n * c.clientWidth / t.width, sy / n * c.clientHeight / t.height]; }""", pid)
        for pid in ("p3", "p2"):                                                                       # the Volume panel and the Ortho view
            pg.evaluate("(pid) => document.querySelector('canvas[data-gl=' + pid + ']').scrollIntoView({block: 'center'})", pid); time.sleep(0.3)
            if cam(pid):                                                                               # (they share a camera group: start centred)
                pg.locator(f"[data-camreset={pid}]").click(); time.sleep(2.0)
            box = pg.evaluate("(pid) => { const r = document.querySelector('canvas[data-gl=' + pid + ']').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; }", pid)
            x, y, before, n0 = box[0] + box[2] * 0.5, box[1] + box[3] * 0.5, middle(pid), len(requests)
            pg.keyboard.down(key); pg.mouse.move(x, y); pg.mouse.down(); pg.mouse.move(x + 40, y + 24, steps=8); pg.mouse.up(); pg.keyboard.up(key); time.sleep(1.8)
            after, c = middle(pid), cam(pid)
            assert abs(after[0] - before[0] - 40) < 10 and abs(after[1] - before[1] - 24) < 10, (pid, before, after)     # the picture follows the pointer
            assert c["pan"] and (c["azimuth"], c["elevation"], c["zoom"]) == (35, 25, 1), c                             # moved, not turned or zoomed
            assert not [u for u in requests[n0:] if "vol3d" in u or "oplane" in u or "/panel/" in u]
            assert cam("p2" if pid == "p3" else "p3")["pan"] == c["pan"]                                                 # the camera group moves together
            # turning and zooming keep the view where it was put
            pg.mouse.move(x, y); pg.mouse.down(); pg.mouse.move(x + 40, y, steps=4); pg.mouse.up(); time.sleep(1.8)
            assert cam(pid)["pan"] == c["pan"] and cam(pid)["azimuth"] != 35
            pg.keyboard.down("Control"); pg.mouse.wheel(0, -200); pg.keyboard.up("Control"); time.sleep(1.8)
            assert cam(pid)["pan"] == c["pan"] and cam(pid)["zoom"] > 1
            pg.locator(f"[data-camreset={pid}]").click(); time.sleep(2.2)
            assert cam(pid) is None and pg.evaluate(f"GL3.{pid}.cam.pan") is None
            assert abs(middle(pid)[0] - before[0]) < 3 and abs(middle(pid)[1] - before[1]) < 3
        assert not errors, errors


def test_a_browser_without_webgl_can_pan_the_server_drawn_picture(server3d):
    ui = server3d
    with pw.sync_playwright() as p:
        br = p.chromium.launch()
        pg = br.new_page(viewport={"width": 1300, "height": 2000}); errors = []; requests = []
        pg.add_init_script("const g = HTMLCanvasElement.prototype.getContext; HTMLCanvasElement.prototype.getContext = function (k, ...a) { return k === 'webgl2' ? null : g.call(this, k, ...a); };")
        pg.on("pageerror", lambda e: errors.append(str(e))); pg.on("request", lambda r: requests.append(r.url))
        pg.goto(f"http://127.0.0.1:{ui}/")
        im = pg.locator("img[data-cam=p3]")
        pg.wait_for_function("(() => { const e = document.querySelector('img[data-cam=p3]'); return e && e.naturalWidth > 0; })()", timeout=60000)
        pg.evaluate("document.querySelector('img[data-cam=p3]').scrollIntoView({block: 'center'})")
        b = im.bounding_box(); x, y = b["x"] + b["width"] / 2, b["y"] + b["height"] / 2
        pg.keyboard.down("Meta"); pg.mouse.move(x, y); pg.mouse.down(); pg.mouse.move(x + 60, y + 30, steps=5); pg.mouse.up(); pg.keyboard.up("Meta"); time.sleep(3.0)
        from test_e2e import http
        cam = json.loads(http(ui, "state")[2])["scene"]["panels"]["p3"]["params"]["camera"]
        assert cam["pan"] and (cam["azimuth"], cam["elevation"]) == (35, 25), cam
        assert any("cam=35,25,1," in u for u in requests), [u for u in requests if "cam=" in u]              # the preview pictures carry the pan
        assert not errors, errors
