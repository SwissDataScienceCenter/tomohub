"""M5b: curtain / blink / checker viewers, the per-slice difference panel linked to a viewer's z cursor, and the ring correlation after removing a translation."""
import time

import numpy as np
import pytest

from tomohub import fourier, render
from tomohub.errors import TomoHubError
from tomohub.hub import Hub
from tomohub.synthetic import make_phantom_scan

DISKS = ((0.0, 0.0, 0.34, 0.020), (0.16, -0.10, 0.07, 0.060), (-0.14, 0.14, 0.05, 0.040))
W = 64


def test_compose_pair_curtain_and_checker():
    a, b = np.zeros((6, 10)), np.ones((6, 10))
    c = render.compose_pair(a, b, "curtain", 0.4)
    assert (c[:, :4] == 0).all() and (c[:, 4:] == 1).all()
    k = render.compose_pair(a, b, "checker", cell=2)
    assert k[0, 0] == 0 and k[0, 2] == 1 and k[2, 0] == 1 and k[2, 2] == 0


def shifted(img, dy, dx):
    f = np.fft.fft2(img)
    fy, fx = np.fft.fftfreq(img.shape[0])[:, None], np.fft.fftfreq(img.shape[1])[None, :]
    return np.fft.ifft2(f * np.exp(-2j * np.pi * (fy * dy + fx * dx))).real                    # b(x) = a(x - d)


def test_the_shift_is_estimated_and_removing_it_restores_the_ring_correlation():
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[:128, :128]
    base = sum(np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s ** 2)) for cy, cx, s in [(60, 70, 8), (40, 50, 4), (90, 40, 6), (70, 95, 3)]) + 0.02 * rng.normal(size=(128, 128))
    sa = [base]
    sb = [shifted(base, 1.3, -2.6)]
    dy, dx = fourier.estimate_shift(sa, sb)
    assert abs(dy - 1.3) < 0.1 and abs(dx + 2.6) < 0.1
    plain = fourier.ring_correlation(sa, sb)["correlation"]
    fixed = fourier.ring_correlation(sa, sb, shift=(dy, dx))["correlation"]
    assert plain[40:].mean() < 0.5 and fixed[:40].mean() > 0.97                                 # a shift anti-correlates the high rings; undone, they agree


@pytest.fixture
def hub(tmp_path):
    spec, info = make_phantom_scan(str(tmp_path / "ph"), n_proj=120, shape=(8, W), centre=31.4, disks=DISKS, stop=180.0, endpoint=False)
    h = Hub(workspace_root=str(tmp_path / "ws"), scene_path=str(tmp_path / "scene.json"), read_roots=[str(tmp_path)])
    h.open_scan("ph", spec=spec)
    h.apply({"sources": {"scan": {"workspace": "ph"}}})
    h.scan_edit({"rotation_centre": {"column": 31.4}})
    return h


def wait(h, jid, tries=900):
    for _ in range(tries):
        p = h.jobs_info("poll", jid)
        if p["state"] in ("done", "failed", "cancelled", "interrupted"):
            return p
        time.sleep(0.1)
    raise AssertionError(f"{jid} still {p['state']}")


def make_recon(h, **kw):
    rid = h.run_job("reconstruct", {"backend": "numpy", "destripe": 0, **kw})["id"]
    assert wait(h, rid)["state"] == "done"
    return rid


def pyramids_done(h, *ids):
    for _ in range(200):
        if all(h.volume_meta(i)["pyramid"]["state"] == "done" for i in ids):
            return
        time.sleep(0.1)
    raise AssertionError("pyramid not done")


def test_compare_displays_meta_and_snapshot_and_refusals(hub):
    a, b = make_recon(hub), make_recon(hub, centre=33.4)
    pyramids_done(hub, a, b)
    for mode in ("curtain", "blink", "checker"):
        m = hub.volume_meta(a, b, mode)
        assert m["against"] == b and m["against_pyramid"]["state"] == "done" and m["against_pyramid"]["qlo"] is not None and m["pyramid"]["state"] == "done"
        assert 0 in m["pyramid"]["done_levels"]
    with pytest.raises(TomoHubError) as e:
        hub.volume_meta(a, None, "curtain")
    assert e.value.code == "no_against"
    small = make_recon(hub, rows=[0, 4])
    with pytest.raises(TomoHubError) as e:
        hub.volume_meta(a, small, "checker")
    assert e.value.code == "grid_mismatch"
    hub.apply({"panels": {"new:v": {"type": "viewer", "params": {"recon": a, "against": b, "display": "curtain", "split": 0.3}}}})
    r1 = hub.render_panel("p1", 400, 300)
    hub.apply({"panels": {"p1": {"params": {"display": "checker", "cell": 16}}}})
    r2 = hub.render_panel("p1", 400, 300)
    assert r1.png[:4] == b"\x89PNG" and r2.png[:4] == b"\x89PNG" and r1.png != r2.png
    with pytest.raises(TomoHubError):
        hub.apply({"panels": {"p1": {"params": {"display": "wipe"}}}})


def test_the_slice_error_panel_follows_and_sets_the_viewer_cursor(hub):
    a, b = make_recon(hub), make_recon(hub, centre=33.4)
    pyramids_done(hub, a, b)
    hub.apply({"panels": {"new:v": {"type": "viewer", "params": {"recon": a, "against": b, "display": "diff", "cursor": [3, 20, 20]}},
                          "new:e": {"type": "slice_error", "params": {"viewer": "p1"}}}})
    d = hub.describe("p2")
    assert d["a"] == a and d["b"] == b and d["max"] > 0 and 1 <= len(d["worst_slices"]) <= 5            # the pair comes from the viewer
    for metric in ("rms", "relative", "correlation"):
        hub.apply({"panels": {"p2": {"params": {"metric": metric}}}})
        r = hub.render_panel("p2", 600, 400)
        assert r.png[:4] == b"\x89PNG" and "stats" in r.axes and len(r.png) > 4000
    r = hub.render_panel("p2", 600, 400, line=False)
    x0, y0, x1, y1 = r.axes["stats"]["bbox"]
    xl = r.axes["stats"]["xlim"]
    fx = x0 + (6.0 - xl[0]) / (xl[1] - xl[0]) * (x1 - x0)                                       # a click at z = 6
    patch = hub.click("p2", fx, 0.5)
    assert patch["panels"]["p1"]["params"]["cursor"][0] in (5, 6, 7) and patch["panels"]["p1"]["params"]["cursor"][1:] == [20, 20]
    hub.apply(patch)
    assert hub.scene.state["panels"]["p1"]["params"]["cursor"][0] == patch["panels"]["p1"]["params"]["cursor"][0]
    with pytest.raises(TomoHubError) as e:
        hub.apply({"panels": {"p2": {"params": {"viewer": "p9"}}}})
        hub.render_panel("p2", 400, 300); hub.describe("p2")
    # a linked viewer follows the click through the cursor group
    hub.apply({"panels": {"new:w": {"type": "viewer", "params": {"recon": b}}}})
    hub.apply({"panels": {"p1": {"link": {"cursor": "vol"}}, "p3": {"link": {"cursor": "vol"}}}})
    hub.apply({"panels": {"p1": {"params": {"cursor": [2, 10, 10]}}}})
    assert hub.scene.state["panels"]["p3"]["params"]["cursor"] == [2, 10, 10]


def test_spectrum_align_reports_the_shift_between_two_centres(hub):
    a, b = make_recon(hub), make_recon(hub, centre=33.4)                                        # 2 px different centre: a translation
    plain = hub.analyze("spectrum", params={"recons": [a, b], "slices": 4, "bins": 32})["recons"][b]
    al = hub.analyze("spectrum", params={"recons": [a, b], "slices": 4, "bins": 32, "align": True})["recons"][b]
    assert abs(max(abs(v) for v in al["shift_yx_voxels"]) - 2.0) < 0.8 and al["aligned"] and not plain["aligned"]
    assert al["correlation_per_band"][2] > plain["correlation_per_band"][2]                      # removing the shift raises the mid-frequency agreement
    hub.apply({"panels": {"new:s": {"type": "spectrum", "params": {"recons": [a, b], "show": "correlation", "align": True, "slices": 3}}}})
    assert hub.render_panel("p1", 500, 350).png[:4] == b"\x89PNG"


pw = pytest.importorskip("playwright.sync_api")


@pytest.fixture
def cserver(tmp_path):
    import os
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", "/myhome/tt_viewer/.browsers")
    from test_e2e import free_port, http, start, stop
    spec, info = make_phantom_scan(str(tmp_path / "data" / "ph"), n_proj=60, shape=(8, 48), centre=23.4, disks=DISKS, stop=180.0, endpoint=False)
    ws, ui, mp = tmp_path / "ws", free_port(), free_port()
    h = Hub(str(ws), read_roots=[str(tmp_path)])
    h.open_scan("ph", spec=spec); h.apply({"sources": {"scan": {"workspace": "ph"}}}); h.scan_edit({"rotation_centre": {"column": 23.4}})
    a, b = make_recon(h), make_recon(h, centre=25.4)
    pyramids_done(h, a, b)
    proc = start(ws, tmp_path / "data", ui, mp, tmp_path / "s.log")
    full = {"w": 2, "h": 1}
    rng = [0.0, 0.05]
    http(ui, "apply", {"patch": {"sources": {"scan": {"workspace": "ph"}}, "panels": {
        "new:c": {"type": "viewer", "params": {"recon": a, "against": b, "display": "curtain", "split": 0.5, "range": rng, "cursor": [4, 24, 24]}, "link": {"cursor": None, "zoom": None, "range": None}},
        "new:a": {"type": "viewer", "params": {"recon": a, "range": rng, "cursor": [4, 24, 24]}, "link": {"cursor": None, "zoom": None, "range": None}},
        "new:b": {"type": "viewer", "params": {"recon": b, "range": rng, "cursor": [4, 24, 24]}, "link": {"cursor": None, "zoom": None, "range": None}},
        "new:e": {"type": "slice_error", "params": {"viewer": "p1"}}}}})
    yield ui, a, b
    stop(proc)


GRAB = """(sel) => { const c = document.querySelector(sel), x = c.getContext('2d'); const d = x.getImageData(0, 0, c.width, c.height); return {w: c.width, h: c.height, d: Array.from(d.data)}; }"""


def region(img, x0, x1, y0=40):
    w, h, d = img["w"], img["h"], np.asarray(img["d"], np.uint8).reshape(img["h"], img["w"], 4)
    return d[y0:h, int(x0 * w):int(x1 * w), :3].astype(int)


def test_the_browser_draws_curtain_blink_checker_and_the_slice_error_marker(cserver):
    ui, a, b = cserver
    from test_e2e import http
    import json
    with pw.sync_playwright() as p:
        br = p.chromium.launch(); pg = br.new_page(viewport={"width": 1300, "height": 2200}); errors = []
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None); pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(f"http://127.0.0.1:{ui}/")
        sel = lambda pid: f'[data-vc="{pid}:z"]'
        pg.wait_for_function("(() => { const c = document.querySelectorAll('[data-vc]'); return c.length >= 9 && ['p1', 'p2', 'p3'].every(p => !document.querySelector('#vm' + p).textContent); })()", timeout=20000)
        time.sleep(2.0)                                                                           # tiles arrive and are drawn
        cur, ia, ib = (pg.evaluate(GRAB, sel(q)) for q in ("p1", "p2", "p3"))
        assert cur["w"] == ia["w"] == ib["w"] and cur["h"] == ia["h"]
        assert np.abs(region(ia, 0, 1) - region(ib, 0, 1)).mean() > 0.5                              # the two Reconstructions do look different
        assert np.abs(region(cur, 0.05, 0.40) - region(ia, 0.05, 0.40)).mean() < 0.3                 # left of the divider = a
        assert np.abs(region(cur, 0.60, 0.95) - region(ib, 0.60, 0.95)).mean() < 0.3                 # right of it = b
        # the divider is saved when dragged
        box = pg.evaluate("(() => { const r = document.querySelector('[data-vc=\"p1:z\"]').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; })()")
        pg.mouse.move(box[0] + box[2] * 0.5, box[1] + box[3] * 0.5); pg.mouse.down(); pg.mouse.move(box[0] + box[2] * 0.25, box[1] + box[3] * 0.5, steps=4); pg.mouse.up()
        time.sleep(1.0)
        assert abs(json.loads(http(ui, "state")[2])["scene"]["panels"]["p1"]["params"]["split"] - 0.25) < 0.04
        # blink: the picture alternates
        http(ui, "apply", {"patch": {"panels": {"p1": {"params": {"display": "blink"}}}}})
        time.sleep(1.5)
        shots = []
        for _ in range(4):
            shots.append(region(pg.evaluate(GRAB, sel("p1")), 0.05, 0.95, 40).copy()); time.sleep(0.75)
        diffs = [np.abs(shots[i] - shots[i + 1]).mean() for i in range(3)]
        assert max(diffs) > 0.5, diffs
        pg.evaluate("1")
        # checker: top-left cell is a, the neighbouring cell b
        http(ui, "apply", {"patch": {"panels": {"p1": {"params": {"display": "checker", "cell": 40}}}}})
        time.sleep(1.5)
        ck = pg.evaluate(GRAB, sel("p1")); dpr = ck["w"] / pg.evaluate("document.querySelector('[data-vc=\"p1:z\"]').getBoundingClientRect().width")
        c = int(40 * dpr)
        cell = lambda i, j, im: np.asarray(im["d"], np.uint8).reshape(im["h"], im["w"], 4)[i * c + c // 4:i * c + 3 * c // 4, j * c + c // 4:j * c + 3 * c // 4, :3].astype(int)
        assert np.abs(cell(2, 2, ck) - cell(2, 2, ia)).mean() < 0.3 and np.abs(cell(2, 3, ck) - cell(2, 3, ib)).mean() < 0.3
        # the per-slice panel: its marker follows the viewer's z cursor and a click on the curve sets it
        mark = lambda: pg.evaluate("(() => { const k = document.querySelector('#kp4'); return k ? [getComputedStyle(k).display, k.style.left] : null; })()")
        pg.wait_for_function("(() => { const k = document.querySelector('#kp4'); return k && getComputedStyle(k).display === 'block'; })()", timeout=10000)
        left0 = mark()[1]
        pg.evaluate("document.querySelector('[data-vs=\"p1:z\"]').value = 1; document.querySelector('[data-vs=\"p1:z\"]').dispatchEvent(new Event('input'))")
        time.sleep(0.3)
        assert mark()[1] != left0
        before = json.loads(http(ui, "state")[2])["scene"]["panels"]["p1"]["params"]["cursor"]
        wd = pg.evaluate("document.querySelector('img[data-click=p4]').getBoundingClientRect().width")
        pg.locator("img[data-click=p4]").click(position={"x": wd * 0.9, "y": 150})            # near the right end of the curve: a high slice
        time.sleep(1.5)
        z = json.loads(http(ui, "state")[2])["scene"]["panels"]["p1"]["params"]["cursor"]
        assert z is not None and z[0] >= 5 and z[0] != (before[0] if before else -1), (before, z)
        assert not errors, errors
        br.close()
