"""The 3D panels' header controls: reset view and the colormap chooser act in the browser (not just in the Scene)."""
import json
import time

import pytest

from test_3d import pw, server3d  # noqa: F401  (fixture)


def test_reset_view_and_colormap_chooser(server3d):
    from test_e2e import http
    ui = server3d
    with pw.sync_playwright() as p:
        br = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        pg = br.new_page(viewport={"width": 1300, "height": 2000}); errors = []
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None); pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(f"http://127.0.0.1:{ui}/")
        pg.wait_for_function("(() => { const a = GL3.p2, b = GL3.p3; return a && a.planes.z && b && b.vol; })()", timeout=60000)
        state = lambda: json.loads(http(ui, "state")[2])["scene"]["panels"]
        stats = lambda pid: pg.evaluate("""(pid) => { const c = document.querySelector('canvas[data-gl=' + pid + ']'), t = document.createElement('canvas'); t.width = c.width; t.height = c.height;
            const x = t.getContext('2d'); x.drawImage(c, 0, 0); const d = x.getImageData(0, 0, t.width, t.height).data; let s = 0; for (let i = 0; i < d.length; i++) s += d[i] * (i % 97); return s; }""", pid)
        box = pg.evaluate("(() => { const r = document.querySelector('canvas[data-gl=p3]').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; })()")
        for pid in ("p3", "p2"):
            pg.evaluate("(pid) => document.querySelector('canvas[data-gl=' + pid + ']').scrollIntoView({block: 'center'})", pid)      # clear of the fixed footer
            box = pg.evaluate("(pid) => { const r = document.querySelector('canvas[data-gl=' + pid + ']').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; }", pid)
            pg.mouse.move(box[0] + box[2] * 0.5, box[1] + box[3] * 0.5); pg.mouse.down(); pg.mouse.move(box[0] + box[2] * 0.8, box[1] + box[3] * 0.3, steps=8); pg.mouse.up(); time.sleep(1.8)
            assert state()[pid]["params"]["camera"] is not None
            turned = stats(pid)
            pg.locator(f"[data-camreset={pid}]").click(); time.sleep(2.2)
            assert state()[pid]["params"]["camera"] is None, pid
            cam = pg.evaluate(f"GL3.{pid}.cam")
            assert cam["azimuth"] == 35 and cam["elevation"] == 25, (pid, cam)
            assert stats(pid) != turned, pid                                     # and it was redrawn
        # colormap chooser: p3 (volume) changes colours
        before = stats("p3")
        pg.select_option("[data-cm=p3]", "viridis"); time.sleep(2.2)
        assert state()["p3"]["params"]["colormap"] == "viridis"
        assert pg.evaluate("GL3.p3.o.cmap") == "viridis"
        assert stats("p3") != before
        # the Ortho view takes the colormap of its Slice viewer: choosing on the Ortho view must act too
        before = stats("p2")
        pg.select_option("[data-cm=p2]", "magma"); time.sleep(2.2)
        assert pg.evaluate("GL3.p2.o.cmap") == "magma", pg.evaluate("GL3.p2.o.cmap")
        assert stats("p2") != before
        assert not errors, errors


def test_iso_surface_mode_has_a_level_slider_instead_of_the_threshold(server3d):
    from test_e2e import http
    ui = server3d
    with pw.sync_playwright() as p:
        br = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        pg = br.new_page(viewport={"width": 1300, "height": 2000}); errors = []
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None); pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(f"http://127.0.0.1:{ui}/")
        pg.wait_for_function("(() => { const b = GL3.p3; return b && b.vol; })()", timeout=60000)
        state = lambda: json.loads(http(ui, "state")[2])["scene"]["panels"]["p3"]["params"]
        shown = lambda sel: pg.evaluate(f"getComputedStyle(document.querySelector('{sel}')).display !== 'none'")
        stats = lambda: pg.evaluate("""() => { const c = document.querySelector('canvas[data-gl=p3]'), t = document.createElement('canvas'); t.width = c.width; t.height = c.height;
            const x = t.getContext('2d'); x.drawImage(c, 0, 0); const d = x.getImageData(0, 0, t.width, t.height).data; let s = 0; for (let i = 0; i < d.length; i++) s += d[i] * (i % 97); return s; }""")
        assert state()["mode"] == "volume" and shown("[data-thrw=p3]") and not shown("[data-levw=p3]")
        pg.select_option("[data-mode=p3]", "iso"); time.sleep(2.0)
        assert state()["mode"] == "iso" and not shown("[data-thrw=p3]") and shown("[data-levw=p3]")
        rg = pg.evaluate("GL3.p3.range")
        before = stats()
        pg.evaluate("(() => { const e = document.querySelector('[data-lev=p3]'); e.value = 0.8; e.dispatchEvent(new Event('input')); })()"); time.sleep(2.5)
        lv = state()["levels"]
        assert lv and abs(lv[0] - (rg[0] + 0.8 * (rg[1] - rg[0]))) < 1e-4 * abs(rg[1] - rg[0]) + 1e-6, (lv, rg)
        assert stats() != before                                                  # the surface moved
        assert abs(float(pg.evaluate("document.querySelector('[data-lev=p3]').value")) - 0.8) < 0.01
        pg.select_option("[data-mode=p3]", "volume"); time.sleep(2.0)
        assert shown("[data-thrw=p3]") and not shown("[data-levw=p3]")
        assert not errors, errors


def test_3d_zoom_needs_cmd_or_ctrl_so_the_plain_wheel_scrolls_the_page(server3d):
    from test_e2e import http
    ui = server3d
    with pw.sync_playwright() as p:
        br = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        pg = br.new_page(viewport={"width": 1300, "height": 700}); errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.add_init_script("localStorage.setItem('tomohub.pinTop', '0')")        # these scroll a panel to the top of the window: the pinned top bar would cover it
        pg.goto(f"http://127.0.0.1:{ui}/")
        pg.wait_for_function("(() => { const a = GL3.p2, b = GL3.p3; return a && a.planes.z && b && b.vol; })()", timeout=60000)
        zoom = lambda pid: pg.evaluate(f"GL3.{pid}.cam.zoom")
        def over(pid):                                                                      # scroll the panel into view, then a point on its canvas
            pg.evaluate("(pid) => document.querySelector('canvas[data-gl=' + pid + ']').scrollIntoView({block: 'start'})", pid); time.sleep(0.3)
            return pg.evaluate("(pid) => { const r = document.querySelector('canvas[data-gl=' + pid + ']').getBoundingClientRect(); return [r.left + r.width / 2, r.top + Math.min(r.height / 2, 150)]; }", pid)
        for pid in ("p3", "p2"):
            z0, (x, y), s0 = zoom(pid), over(pid), pg.evaluate("window.scrollY")
            pg.mouse.move(x, y); pg.mouse.wheel(0, -300 if s0 > 300 else 300); time.sleep(0.8)          # towards free room (the last panel is at the page end)
            assert zoom(pid) == z0, pid                                                     # a plain wheel does not zoom ...
            assert pg.evaluate("window.scrollY") != s0, pid                                   # ... it scrolls the page
            x, y = over(pid)
            for key in ("Control", "Meta"):
                z1, s1 = zoom(pid), pg.evaluate("window.scrollY")
                pg.keyboard.down(key); pg.mouse.move(x, y); pg.mouse.wheel(0, -300); pg.keyboard.up(key); time.sleep(0.8)
                assert zoom(pid) > z1, (pid, key)                                            # Ctrl or Cmd + wheel zooms in
                assert pg.evaluate("window.scrollY") == s1, (pid, key)                        # and the page stays put
        assert not errors, errors
