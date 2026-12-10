"""Background jobs in the page: every job reports a label and a progress (the Status), the pyramid and the node's x copy report theirs while they are built, the page shows a chip
with a bar in the brand bar and a popover with a bar and a cancel button per job, and a finished job stays visible for a moment."""
import os
import time

import numpy as np
import pytest

from tomohub import pyramid, recons
from tomohub.hub import Hub

from test_viewer import fake_recon


def running(ws, rid, done, total, pid=None, **recipe):
    rd = recons.recon_dir(ws, rid); os.makedirs(rd, exist_ok=True)
    recons.write_json(os.path.join(rd, "recipe.json"), {"kind": "reconstruct", "rows": [0, total], "bin": 2, "centre": 1009.2, "filter": "ram-lak", "n_views": 1800, **recipe})
    recons.write_json(os.path.join(rd, "status.json"), {"state": "running", "pid": pid or os.getpid(), "done_rows": done, "total_rows": total})
    return rd


def test_pyramid_and_x_copy_report_their_progress_while_they_are_built(tmp_path, monkeypatch):
    monkeypatch.setenv("TOMOHUB_CACHE_DIR", str(tmp_path / "cache"))
    fake_recon(str(tmp_path / "ws"), shape=(40, 300, 400))
    rd = recons.recon_dir(str(tmp_path / "ws"), "r1")
    seen = []
    real = pyramid.write_json
    monkeypatch.setattr(pyramid, "write_json", lambda p, o: (seen.append((os.path.basename(p), o)), real(p, o))[1])
    monkeypatch.setattr(pyramid.time, "time", lambda t=iter(range(10 ** 6)): float(next(t)) * 2.0)           # a clock that always says "a second has gone by": every chunk reports
    pyramid.build(rd)
    pyramid.build_x_cache(rd, min_voxels=1)
    prog = [o["progress"] for n, o in seen if n == "pyramid.json" and "progress" in o]
    assert prog and all(p["total"] > 0 and 0 < p["done"] <= p["total"] for p in prog) and [p["done"] for p in prog] == sorted(p["done"] for p in prog)
    assert abs(prog[-1]["done"] - prog[-1]["total"]) < 1e-6 or prog[-1]["level"] < prog[-1]["levels"]
    assert "progress" not in [o for n, o in seen if n == "pyramid.json"][-1]                               # a finished pyramid carries no progress
    xp = [o for n, o in seen if n == "L0_x.npy.progress"]
    assert xp and xp[-1]["done"] == xp[-1]["total"] == 40 and [o["done"] for o in xp] == sorted(o["done"] for o in xp)
    assert not any(f.endswith(".progress") for f in os.listdir(os.path.dirname(pyramid.x_cache_path(rd))))     # nothing left behind


def test_status_lists_each_job_with_a_label_a_key_and_what_can_be_cancelled(tmp_path, monkeypatch):
    monkeypatch.setenv("TOMOHUB_CACHE_DIR", str(tmp_path / "cache"))
    h = Hub(workspace_root=str(tmp_path / "ws"), scene_path=str(tmp_path / "scene.json"), read_roots=[str(tmp_path)])
    np.save(tmp_path / "v.npy", np.random.default_rng(0).normal(size=(12, 40, 48)).astype(np.float32))
    h.import_volume("rv", str(tmp_path / "v.npy"))
    for _ in range(100):
        if h.jobs_info("poll", "r1")["state"] == "done":
            break
        time.sleep(0.1)
    h.apply({"sources": {"scan": {"workspace": "rv"}}})
    ws = h.scan.workspace.root
    assert h.status()["jobs"] == [] or all(j["kind"] in ("pyramid", "x copy") for j in h.status()["jobs"])
    running(ws, "r2", 10, 40)
    pj = os.path.join(pyramid.pyramid_dir(recons.recon_dir(ws, "r1")), "pyramid.json")
    for _ in range(100):                                                                          # let the builder of r1 finish before it is replaced by a made-up one
        if recons.read_json(pj, {}).get("state") == "done":
            break
        time.sleep(0.1)
    recons.write_json(pj, {**recons.read_json(pj), "state": "building", "progress": {"done": 250.0, "total": 1000.0, "level": 1, "levels": 3}})
    xp = pyramid.x_cache_path(recons.recon_dir(ws, "r1")) + ".progress"; os.makedirs(os.path.dirname(xp), exist_ok=True)
    recons.write_json(xp, {"done": 5, "total": 12})
    jobs = {j["key"]: j for j in h.status()["jobs"]}
    r2 = jobs["r2"]
    assert (r2["done"], r2["total"], r2["cancel"], r2["unit"]) == (10, 40, True, "rows") and r2["label"].startswith("r2 · reconstruct") and "bin 2" in r2["label"] and "centre 1009.20" in r2["label"]
    assert jobs["pyramid:r1"]["done"] == 250 and jobs["pyramid:r1"]["total"] == 1000 and not jobs["pyramid:r1"]["cancel"] and "zoom levels (1 of 3)" in jobs["pyramid:r1"]["label"]
    assert jobs["xcopy:r1"]["done"] == 5 and jobs["xcopy:r1"]["total"] == 12 and not jobs["xcopy:r1"]["cancel"]
    old = time.time() - 3600; os.utime(pj, (old, old)); os.utime(xp, (old, old))                # a record nobody has refreshed belongs to a builder that is gone
    assert set(j["key"] for j in h.status()["jobs"]) == {"r2"}
    h.cancel_job("r2")
    assert os.path.exists(os.path.join(recons.recon_dir(ws, "r2"), "cancel"))
    assert h.status()["reconstructions"][-1]["error"] is None


@pytest.fixture
def server(tmp_path):
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", "/myhome/tt_viewer/.browsers")
    from test_e2e import free_port, http, start, stop
    h = Hub(workspace_root=str(tmp_path / "ws"), scene_path=str(tmp_path / "scene.json"), read_roots=[str(tmp_path)])
    np.save(tmp_path / "v.npy", np.random.default_rng(0).normal(size=(12, 40, 48)).astype(np.float32))
    h.import_volume("rv", str(tmp_path / "v.npy"))
    for _ in range(100):
        if h.jobs_info("poll", "r1")["state"] == "done":
            break
        time.sleep(0.1)
    h.apply({"sources": {"scan": {"workspace": "rv"}}})
    ui, mp = free_port(), free_port()
    proc = start(tmp_path / "ws", tmp_path, ui, mp, tmp_path / "s.log")
    for _ in range(300):                                                                       # a loaded machine takes a while before the page's port answers
        try:
            http(ui, "apply", {"patch": {"sources": {"scan": {"workspace": "rv"}}}})
            break
        except OSError:
            time.sleep(0.5)
    yield ui, h.scan.workspace.root
    stop(proc)


def test_the_page_shows_a_chip_with_a_bar_a_popover_with_cancel_and_the_outcome(server):
    ui, ws = server
    pw = pytest.importorskip("playwright.sync_api")
    rd = running(ws, "r2", 10, 40)
    with pw.sync_playwright() as p:
        pg = p.chromium.launch().new_page(viewport={"width": 1300, "height": 800}); errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(f"http://127.0.0.1:{ui}/")
        pg.wait_for_function("document.getElementById('jobs').classList.contains('on')", timeout=20000)
        chip = lambda: pg.evaluate("""() => ({text: document.getElementById('jobchip').innerText, w: document.querySelector('#jobchip .pb i').style.width,
            box: document.getElementById('jobs').getBoundingClientRect().toJSON(), rows: document.querySelectorAll('.jrow').length})""")
        c = chip()
        assert "r2 · reconstruct" in c["text"] and "25%" in c["text"] and c["w"] == "25%" and c["box"]["right"] > 1000 and c["box"]["top"] < 60, c      # at the right of the top bar
        recons.write_json(os.path.join(rd, "status.json"), {"state": "running", "pid": os.getpid(), "done_rows": 30, "total_rows": 40})
        pg.wait_for_function("document.getElementById('jobchip').innerText.includes('75%')", timeout=10000)
        pj = os.path.join(pyramid.pyramid_dir(recons.recon_dir(ws, "r1")), "pyramid.json")
        meta = recons.read_json(pj); recons.write_json(pj, {**meta, "state": "building", "progress": {"done": 500.0, "total": 1000.0, "level": 1, "levels": 2}})
        pg.wait_for_function("document.querySelectorAll('.jrow').length === 2", timeout=10000)
        assert "+1" in chip()["text"]
        pg.hover("#jobchip")
        rows = pg.evaluate("""() => [...document.querySelectorAll('.jrow')].map(r => ({lab: r.querySelector('.lab').textContent, sub: r.querySelector('.sub').textContent, cancel: !r.querySelector('button').hidden,
            visible: r.getBoundingClientRect().height > 0}))""")
        assert rows[0]["cancel"] and rows[0]["visible"] and "30/40 rows" in rows[0]["sub"], rows
        assert "zoom levels" in rows[1]["lab"] and not rows[1]["cancel"] and "50%" in rows[1]["sub"], rows
        pg.click(".jrow button:not([hidden])")
        for _ in range(40):
            if os.path.exists(os.path.join(rd, "cancel")):
                break
            time.sleep(0.1)
        assert os.path.exists(os.path.join(rd, "cancel"))                                          # the button reached the job
        recons.write_json(pj, meta)                                                                # the pyramid is done
        recons.write_json(os.path.join(rd, "status.json"), {"state": "failed", "error": "boom: out of memory", "done_rows": 30, "total_rows": 40})
        pg.wait_for_function("document.getElementById('jobchip').innerText.includes('boom')", timeout=10000)
        assert pg.evaluate("document.querySelector('.jrow.bad') !== null") and "✗" in pg.inner_text("#jobchip")
        assert not errors, errors


def test_the_top_stays_while_scrolling_unless_unpinned(server):
    ui, ws = server
    pw = pytest.importorskip("playwright.sync_api")
    from test_e2e import http
    http(ui, "apply", {"patch": {"panels": {f"new:{k}": {"type": "viewer", "params": {"recon": "r1"}} for k in "abc"}}})
    rd = running(ws, "r2", 10, 40)
    with pw.sync_playwright() as p:
        pg = p.chromium.launch().new_page(viewport={"width": 1300, "height": 600}); errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(f"http://127.0.0.1:{ui}/")
        pg.wait_for_function("document.getElementById('jobs').classList.contains('on') && document.querySelectorAll('[data-vc]').length >= 9", timeout=60000)
        tops = lambda: pg.evaluate("() => ['brandbar', 'jobchip', 'status', 'pin'].map(i => Math.round(document.getElementById(i).getBoundingClientRect().top))")
        assert pg.evaluate("document.getElementById('pin').checked")                                  # pinned by default
        pg.evaluate("window.scrollTo(0, 900)"); time.sleep(0.3)
        assert pg.evaluate("window.scrollY") > 300 and all(0 <= t < 150 for t in tops()), tops()    # the logos, the monitor, the status line are still on screen
        pg.uncheck("#pin"); time.sleep(0.3)
        pg.evaluate("window.scrollTo(0, 900)"); time.sleep(0.3)
        t = tops(); assert t[0] < -100 and t[2] < -50, t                                           # unpinned: they scroll away, as before
        assert pg.evaluate("document.querySelector('header').getBoundingClientRect().top") == 0    # and the controls stay
        pg.reload(); pg.wait_for_function("document.getElementById('pin')", timeout=20000)
        assert not pg.evaluate("document.getElementById('pin').checked")                              # the choice is remembered
        assert not errors, errors
