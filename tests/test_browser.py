"""Headless-browser tests (Playwright, Chromium): the page against the real server, including the slow-disk case from M0."""
import json
import os
import time

import pytest

from tomohub.synthetic import make_tiff_scan
from test_e2e import free_port, http, start, stop

pw = pytest.importorskip("playwright.sync_api")
os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", "/myhome/tt_viewer/.browsers")
pytestmark = pytest.mark.e2e


@pytest.fixture
def server(tmp_path, request):
    delay = getattr(request, "param", 0)
    folder = str(tmp_path / "data" / "scan")
    spec, info = make_tiff_scan(folder, n_proj=60)
    ws, ui, mp = tmp_path / "ws", free_port(), free_port()
    if delay:
        os.environ["TOMOHUB_TEST_READ_DELAY_MS"] = str(delay)
    proc = start(ws, tmp_path / "data", ui, mp, tmp_path / "s.log")
    os.environ.pop("TOMOHUB_TEST_READ_DELAY_MS", None)
    # set the Scene up through the same call the browser uses; the Workspace is created from a spec through a tiny in-process Hub (same files)
    from tomohub.hub import Hub
    h = Hub(str(ws), read_roots=[str(tmp_path)]); h.open_scan("demo", spec=spec)
    http(ui, "apply", {"patch": {"sources": {"scan": {"workspace": "demo"}}, "panels": {"new:a": {"type": "projection"}, "new:b": {"type": "frame_stats"}}}})
    yield ui, {**info, "ws": str(ws)}
    stop(proc)


def page_for(browser, ui):
    pg = browser.new_page(viewport={"width": 1200, "height": 800})
    errors = []
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(f"http://127.0.0.1:{ui}/")
    return pg, errors


def test_page_shows_the_scan_and_the_slider_changes_the_projection(server):
    ui, info = server
    with pw.sync_playwright() as p:
        b = p.chromium.launch(); pg, errors = page_for(b, ui)
        pg.wait_for_function("document.getElementById('ip1') && document.getElementById('ip1').textContent.includes('projection 0')", timeout=15000)
        assert "60 projections" in pg.inner_text("#status")
        pg.evaluate("const s=document.getElementById('slider'); s.value=17; s.dispatchEvent(new Event('input')); s.dispatchEvent(new Event('change'))")
        pg.wait_for_function("document.getElementById('ip1').textContent.includes('projection 17')", timeout=10000)
        assert http(ui, "state")[2] and json.loads(http(ui, "state")[2])["scene"]["global"]["projection"] == 17      # committed on release
        pg.select_option("#mode", "counts")
        pg.wait_for_function("document.getElementById('ip1').textContent.includes('range')", timeout=10000)
        assert json.loads(http(ui, "state")[2])["scene"]["global"]["mode"] == "counts"
        pg.wait_for_selector("img#mp2", timeout=10000)
        assert not errors, errors
        b.close()


def test_clicking_the_frame_statistics_picture_jumps_to_that_projection(server):
    ui, info = server
    with pw.sync_playwright() as p:
        b = p.chromium.launch(); pg, errors = page_for(b, ui)
        pg.wait_for_function("document.getElementById('mp2') && document.getElementById('mp2').naturalWidth > 400 && document.getElementById('mp2').complete", timeout=30000)
        # the first picture is the 'computing' message; the overlay marker appears once the real plot is drawn
        pg.wait_for_function("(() => { const k = document.getElementById('kp2'); return k && k.style.display === 'block'; })()", timeout=30000)
        box = pg.locator("img#mp2").bounding_box()
        pg.mouse.click(box["x"] + box["width"] * 0.55, box["y"] + box["height"] * 0.5)
        pg.wait_for_function("document.getElementById('slider').value != '0'", timeout=10000)
        assert 20 <= int(pg.input_value("#slider")) <= 40 and not errors, errors
        b.close()


@pytest.mark.parametrize("server", [300], indirect=True)
def test_a_slow_disk_never_freezes_the_page_and_requests_do_not_pile_up(server):
    """M0 invariant: one tile request in flight per panel, newest wins, and the controls stay responsive while reads are slow."""
    ui, info = server
    with pw.sync_playwright() as p:
        b = p.chromium.launch(); pg, errors = page_for(b, ui)
        pg.wait_for_function("document.getElementById('ip1') && document.getElementById('ip1').textContent.includes('projection 0')", timeout=20000)
        tiles = []
        pg.on("request", lambda r: tiles.append(r.url) if "/tile?" in r.url else None)
        pg.evaluate("""() => { const s=document.getElementById('slider'); let v=0; window.__t0=performance.now();
            return new Promise(res => { const iv=setInterval(()=>{ v+=2; s.value=v; s.dispatchEvent(new Event('input')); if(v>=50){clearInterval(iv); s.dispatchEvent(new Event('change')); res();} }, 15); }); }""")
        # while the slow reads are running, an unrelated request must answer quickly
        lat = pg.evaluate("async () => { const t=performance.now(); await fetch('state'); return performance.now()-t; }")
        assert lat < 250, f"state took {lat:.0f} ms while tile reads were slow"
        pg.wait_for_function("document.getElementById('ip1').textContent.includes('projection 50')", timeout=15000)
        assert len(tiles) <= 8, f"{len(tiles)} tile requests for 25 slider events: requests piled up"
        assert not errors, errors
        b.close()


def test_the_current_projection_marker_moves_without_reloading_the_picture(server):
    ui, info = server
    with pw.sync_playwright() as p:
        b = p.chromium.launch(); pg, errors = page_for(b, ui)
        pg.wait_for_function("(() => { const k = document.getElementById('kp2'); return k && k.style.display === 'block'; })()", timeout=30000)
        src = pg.evaluate("document.getElementById('mp2').src")
        left0 = pg.evaluate("document.getElementById('kp2').getBoundingClientRect().left")
        pg.evaluate("(() => { const s = document.getElementById('slider'); s.value = 40; s.dispatchEvent(new Event('input')); })()")
        left1 = pg.evaluate("document.getElementById('kp2').getBoundingClientRect().left")
        assert left1 > left0 + 5                                  # the line moved at once, before anything is committed
        assert pg.evaluate("document.getElementById('mp2').src") == src      # and the picture was not reloaded
        assert not errors, errors
        b.close()


def test_a_page_loaded_after_another_one_still_gets_its_projection(server):
    """Regression: the server drops a tile request older than the newest it has seen for a panel; a reloaded page (or a second tab) restarted its
    counter at 0 and was dropped forever (204, blank canvas). Sequence numbers are now clock based."""
    ui, info = server
    http(ui, "tile?panel=p1&seq=100000&i=0&mode=counts&flat=mean")          # what an earlier tab left behind
    with pw.sync_playwright() as p:
        b = p.chromium.launch(); pg, errors = page_for(b, ui)
        pg.wait_for_function("document.getElementById('ip1') && document.getElementById('ip1').textContent.includes('projection')", timeout=10000)
        assert not errors, errors
        b.close()


def test_typing_a_range_changes_every_panel_in_its_group(server):
    ui, info = server
    with pw.sync_playwright() as p:
        b = p.chromium.launch(); pg, errors = page_for(b, ui)
        pg.wait_for_function("document.getElementById('ip1') && document.getElementById('ip1').textContent.includes('projection')", timeout=10000)
        http(ui, "apply", {"patch": {"panels": {"new:s": {"type": "sinogram", "params": {"row": 3}}}}})
        pg.wait_for_selector("input#rlp3", timeout=10000)
        pg.wait_for_function("document.getElementById('rlp3').value !== '' && document.getElementById('rlp1').value !== ''", timeout=30000)
        pg.fill("#rlp1", "-1"); pg.fill("#rhp1", "2.5"); pg.press("#rhp1", "Enter")
        pg.wait_for_function("document.getElementById('rlp3').value === '-1' && document.getElementById('rhp3').value === '2.5'", timeout=15000)
        rg = json.loads(http(ui, "state")[2])["scene"]["panels"]
        assert rg["p1"]["params"]["range"] == [-1.0, 2.5] and rg["p3"]["params"]["range"] == [-1.0, 2.5]
        pg.click("button[data-auto=p3]")
        time.sleep(1.0)
        rg = json.loads(http(ui, "state")[2])["scene"]["panels"]
        assert rg["p1"]["params"]["range"] is None and rg["p3"]["params"]["range"] is None
        assert not errors, errors
        b.close()


def _marker_ready(pg, pid="p2"):
    pg.wait_for_function(f"(() => {{ const k = document.getElementById('k{pid}'), m = document.getElementById('m{pid}'); return k && m && k.style.display === 'block' && m.naturalWidth > 100; }})()", timeout=30000)


def test_changing_the_colormap_or_adding_a_panel_leaves_the_other_panels_alive(server):
    """Regression: a rebuild of the panel DOM left the picture panels without an image (their reload key was unchanged) until a page reload."""
    ui, info = server
    with pw.sync_playwright() as p:
        b = p.chromium.launch(); pg, errors = page_for(b, ui)
        _marker_ready(pg)
        pg.select_option("select[data-cm=p1]", "viridis")
        pg.wait_for_function("JSON.stringify(window.pic) !== '{}'"); time.sleep(1.0)
        _marker_ready(pg)
        pg.select_option("#add", "sinogram")
        pg.wait_for_selector("img#mp3", timeout=10000)
        _marker_ready(pg, "p2"); _marker_ready(pg, "p3")
        pg.wait_for_function("document.getElementById('cp1') && document.getElementById('cp1').width > 10")
        assert not errors, errors
        b.close()


def test_panels_can_be_moved_resized_and_stay_packed(server):
    ui, info = server
    with pw.sync_playwright() as p:
        b = p.chromium.launch(); pg, errors = page_for(b, ui)
        _marker_ready(pg)
        grid = lambda: {k: v["grid"] for k, v in json.loads(http(ui, "state")[2])["scene"]["panels"].items()}
        g0 = grid(); assert g0["p1"]["col"] == 0 and g0["p2"]["col"] == 1
        pg.drag_and_drop("span[data-drag=p2]", "#cardp1")                   # p2 takes p1's place in the reading order
        time.sleep(1.0)
        g1 = grid(); assert g1["p2"]["col"] == 0 and g1["p1"]["col"] == 1, g1
        pg.select_option("select[data-w=p2]", "2"); time.sleep(1.0)
        g2 = grid(); assert g2["p2"] == {"row": 0, "col": 0, "w": 2, "h": 1} and g2["p1"]["row"] == 1, g2
        pg.click("button[data-rm=p2]"); time.sleep(1.0)
        g3 = grid(); assert list(g3) == ["p1"] and g3["p1"] == {"row": 0, "col": 0, "w": 1, "h": 1}, g3
        assert not errors, errors
        b.close()


def _fake_recon(ws, shape=(24, 96, 96)):
    """A finished Reconstruction on disk (what the worker leaves), without running one."""
    import numpy as np
    from tomohub import recons
    rd = recons.recon_dir(os.path.join(ws, "demo"), "r1"); os.makedirs(rd)
    z, y, x = np.mgrid[:shape[0], :shape[1], :shape[2]]
    vol = (np.exp(-(((y - 48) ** 2 + (x - 48) ** 2) / 600.0)) * (1 + z / shape[0])).astype("float32")
    np.save(os.path.join(rd, "volume.npy"), vol)
    recons.write_json(os.path.join(rd, "recipe.json"), {"dtype": "float32", "centre": 48.0})
    recons.write_json(os.path.join(rd, "status.json"), {"state": "done", "done_rows": shape[0], "total_rows": shape[0]})
    recons.write_json(os.path.join(rd, "meta.json"), {"shape": list(shape), "range": [0.0, 2.0]})


def test_slice_picture_is_as_tall_as_the_slice_needs():
    import numpy as np
    from tomohub import render
    z = render.draw_slice(np.zeros((300, 300), np.float32), 600, "z", 0, 1)
    y = render.draw_slice(np.zeros((24, 300), np.float32), 600, "y", 0, 1)
    assert y.size[0] == z.size[0] == 600 and y.size[1] < z.size[1] / 3          # a thin y plane gives a thin picture, not a tall frame with white space
    assert abs(z.size[1] - (z.size[0] - 84 + 30)) < 6                           # a square slice: image height = image width (+ margins)


def test_slice_slider_scrubs_without_scene_changes_and_commits_on_release(server):
    ui, info = server
    _fake_recon(info["ws"])
    with pw.sync_playwright() as p:
        b = p.chromium.launch(); pg, errors = page_for(b, ui)
        http(ui, "apply", {"patch": {"panels": {"new:s": {"type": "slice", "params": {"recon": "r1"}}}}})
        pg.wait_for_selector("input[data-sl=p3]", timeout=10000)
        pg.wait_for_function("document.querySelector('[data-sl=p3]').max === '23'", timeout=15000)       # the slider learns the volume's length from the picture
        assert pg.evaluate("document.querySelector('[data-sl=p3]').value") == "12"                           # the middle
        v0 = json.loads(http(ui, "state")[2])["version"]
        src = pg.evaluate("document.getElementById('mp3').src")
        pg.evaluate("(() => { const s = document.querySelector('[data-sl=p3]'); s.value = 5; s.dispatchEvent(new Event('input')); })()")
        pg.wait_for_function(f"document.getElementById('mp3').src !== {json.dumps(src)}", timeout=10000)   # the picture followed the slider
        assert json.loads(http(ui, "state")[2])["version"] == v0                                              # while dragging nothing is committed
        assert pg.evaluate("document.querySelector('[data-idx=p3]').value") == "5"
        pg.evaluate("document.querySelector('[data-sl=p3]').dispatchEvent(new Event('change'))")
        time.sleep(1.0)
        assert json.loads(http(ui, "state")[2])["scene"]["panels"]["p3"]["params"]["index"] == 5
        assert not errors, errors
        b.close()


def test_two_pages_with_different_clocks_do_not_starve_each_other(server):
    """A second tab (or another machine) whose request numbers are higher must not blank this page: requests are ranked per page load."""
    ui, info = server
    http(ui, "tile?panel=p1&cid=otherpage&seq=99999999999999&i=0&mode=counts&flat=mean")
    with pw.sync_playwright() as p:
        b = p.chromium.launch(); pg, errors = page_for(b, ui)
        pg.wait_for_function("document.getElementById('ip1') && document.getElementById('ip1').textContent.includes('projection')", timeout=10000)
        assert not errors, errors
        b.close()
