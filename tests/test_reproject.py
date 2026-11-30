"""Re-projection and the projection error (M4): the numpy forward projector against analytic line integrals, the job end to end on a phantom with a known axis, the
independent centre check on a 360 degree scan, held-out (unused) projections, the panel in every mode, the agent's numbers, resume and refusals."""
import json
import time

import numpy as np
import pytest

from tomohub import recon, reproject
from tomohub.errors import TomoHubError
from tomohub.hub import Hub
from tomohub.synthetic import make_phantom_scan, phantom_sinogram

DISKS = ((0.0, 0.0, 0.34, 0.020), (0.16, -0.10, 0.07, 0.060), (-0.14, 0.14, 0.05, 0.040))
W, TRUE_CENTRE = 96, 47.3


def test_the_forward_projector_gives_the_analytic_line_integrals_of_a_disk():
    n = 128
    c = (n - 1) / 2
    yy, xx = np.mgrid[:n, :n]
    img = ((np.hypot(yy - c, xx - c)) <= 40).astype(np.float32) * 0.02
    ang = np.linspace(0, 180, 30, endpoint=False)
    p = recon.forward_rows(img[None], ang, c, n, backend="numpy")
    t = np.arange(n) - c
    ana = 2 * 0.02 * np.sqrt(np.clip(40 ** 2 - t ** 2, 0, None))
    assert p.shape == (30, 1, n)
    assert abs(p[0, 0].sum() - img.sum()) < 1e-3 * img.sum()                              # mass is conserved
    assert np.abs(p[:, 0] - ana).max() < 0.2 * ana.max() and np.abs(p[:, 0, 20:108] - ana[20:108]).mean() < 0.02 * ana.max()
    assert np.allclose(p[:, 0], p[0, 0], atol=0.12)                                       # a disk looks the same from every angle


def test_a_shifted_axis_lands_on_the_right_detector_column():
    n = 64
    img = np.zeros((1, n, n), np.float32)
    img[0, 31:33, 31:33] = 1.0                                                            # a point on the axis
    p = recon.forward_rows(img, [0.0, 37.0, 90.0], 20.25, 50, backend="numpy")
    for v in range(3):
        assert abs((p[v, 0] * np.arange(50)).sum() / p[v, 0].sum() - 20.25) < 1e-3


def test_reconstruct_then_reproject_a_phantom_closes_the_loop_and_a_wrong_axis_does_not():
    disks = ((0.0, 0.0, 0.36, 0.02), (0.12, -0.08, 0.10, 0.06), (-0.14, 0.10, 0.07, -0.012))
    ang = np.linspace(0, 360, 361, endpoint=False)
    sino = phantom_sinogram(ang, 128, 63.2, disks=disks, rows=2)
    good = recon.forward_rows(recon.fbp_rows(sino, ang, 63.2, backend="numpy"), ang, 63.2, 128, backend="numpy")
    bad = recon.forward_rows(recon.fbp_rows(sino, ang, 64.5, backend="numpy"), ang, 64.5, 128, backend="numpy")
    rel = lambda a: float(np.sqrt(((a - sino) ** 2).mean()) / np.sqrt((sino ** 2).mean()))
    assert rel(good) < 0.02 and abs((good * sino).sum() / (good ** 2).sum() - 1) < 0.01      # amplitude is calibrated: gain 1
    assert rel(bad) > 3 * rel(good)                                                       # on 360 degrees the wrong axis shows


@pytest.fixture
def hub(tmp_path):
    spec, info = make_phantom_scan(str(tmp_path / "ph"), n_proj=240, shape=(6, W), centre=TRUE_CENTRE, disks=DISKS, stop=360.0, endpoint=False)
    h = Hub(workspace_root=str(tmp_path / "ws"), scene_path=str(tmp_path / "scene.json"), read_roots=[str(tmp_path)])
    h.open_scan("ph", spec=spec)
    h.apply({"sources": {"scan": {"workspace": "ph"}}})
    h.scan_edit({"rotation_centre": {"column": TRUE_CENTRE}})
    return h


def wait(h, jid, tries=900):
    for _ in range(tries):
        p = h.jobs_info("poll", jid)
        if p["state"] in ("done", "failed", "cancelled", "interrupted"):
            return p
        time.sleep(0.1)
    raise AssertionError(f"{jid} still {p['state']}")


def recon_and_reproject(h, **kw):
    rid = h.run_job("reconstruct", {"backend": "numpy", "destripe": 0, **{k: v for k, v in kw.items() if k != "rp"}})["id"]
    assert wait(h, rid)["state"] == "done"
    out = h.run_job("reproject", {"recon": rid, "backend": "numpy", **kw.get("rp", {})})
    assert out["id"] == f"reproj:{rid}"
    p = wait(h, out["id"])
    assert p["state"] == "done", p
    return rid


def test_the_job_writes_residual_fit_and_statistics(hub):
    rid = recon_and_reproject(hub)
    rdir = f"{hub.scan.workspace.root}/recons/{rid}"
    st = reproject.read_stats(rdir)
    res, fit = reproject.open_arrays(rdir)
    assert res.shape == fit.shape == (240, 6, W) == tuple(st["shape"]) and res.dtype == np.float16
    assert st["overall"]["relative_rms"] < 0.06 and abs(st["overall"]["gain"] - 1) < 0.02 and st["not_used"] is None and st["caveat"]
    pv = st["per_view"]
    assert len(pv["rms"]) == 240 and all(pv["used"]) and len(st["per_row"]["rms"]) == 6 and len(st["per_column"]["rms"]) == W
    meas = np.asarray(fit, np.float32) + np.asarray(res, np.float32)                       # measured = fit + residual, per projection
    truth = phantom_sinogram(np.linspace(0, 360, 240, endpoint=False), W, TRUE_CENTRE, disks=DISKS, rows=6)
    assert np.abs(meas - truth).max() < 0.02                                                # (the TIFF is uint16 counts)
    s = hub.status()["reconstructions"][0]["reprojection"]
    assert s["state"] == "done" and s["rms"] == st["overall"]["rms"] and s["rms_centred"] <= s["rms"] + 1e-9
    # results written before the centred figures existed get them from the stored per-projection RMS and mean
    legacy = json.load(open(f"{rdir}/reproj/stats.json"))
    for k in ("rms_centred",):
        legacy["per_view"].pop(k, None); [legacy[b].pop(k, None) for b in ("overall", "used")]
    again = reproject.add_centred(legacy)
    assert abs(again["overall"]["rms_centred"] - st["overall"]["rms_centred"]) < 1e-4


def test_the_projection_error_is_an_independent_centre_check_on_360_degrees(hub):
    good = recon_and_reproject(hub)
    bad = recon_and_reproject(hub, centre=TRUE_CENTRE + 1.5)
    a = hub.analyze("reprojection", params={"recon": good, "against": bad})
    assert a["rms_ratio_recon_over_against"] < 0.5 and a["rms_centred_ratio_recon_over_against"] < 0.5 and a["against"]["recon_centre"] == TRUE_CENTRE + 1.5 and "held-out" in a["caveat"]
    assert a["worst_projections"] and len(a["worst_rows"]) <= 8


def test_projections_the_recipe_left_out_are_reported_as_held_out(hub):
    hub.scan_edit({"selection": [{"op": "keep", "parity": "even"}]})
    rid = recon_and_reproject(hub)
    st = reproject.read_stats(f"{hub.scan.workspace.root}/recons/{rid}")
    assert st["used"]["views"] == 120 and st["not_used"]["views"] == 120 and sum(st["per_view"]["used"]) == 120
    assert st["not_used"]["rms"] < 3 * st["used"]["rms"] + 1e-3                              # smooth phantom, odd views fit too
    assert reproject.read_stats(f"{hub.scan.workspace.root}/recons/{rid}")["per_view"]["used"][:4] == [True, False, True, False]
    only = hub.run_job("reproject", {"recon": rid, "views": "used", "backend": "numpy", "force": True})
    assert wait(hub, only["id"])["state"] == "done"
    assert reproject.read_stats(f"{hub.scan.workspace.root}/recons/{rid}")["n_views"] == 120


def test_panel_renders_every_mode_and_the_click_sets_the_projection(hub):
    rid = recon_and_reproject(hub)
    hub.apply({"panels": {"new:e": {"type": "reproj", "params": {}}}})
    pid = [k for k, p in hub.scene.state["panels"].items() if p["type"] == "reproj"][0]
    for show in ("views", "rows", "columns", "image"):
        hub.apply({"panels": {pid: {"params": {"show": show}}}})
        r = hub.render_panel(pid, 480, 360)
        assert r.png[:8] == b"\x89PNG\r\n\x1a\n"
    hub.apply({"panels": {pid: {"params": {"show": "views", "against": rid}}}})
    assert "stats" in hub.render_panel(pid, 480, 360).axes                                   # the marker follows the projection in the browser
    assert hub.click(pid, 0.5, 0.5)["global"]["projection"] in range(240)
    d = hub.describe(pid)
    assert d["recon"] == rid and d["overall"]["rms"] > 0 and d["worst_projections"]
    hub.apply({"panels": {pid: {"params": {"show": "image", "view": 7}}}})
    assert hub.render_panel(pid, 480, 360).png


def test_panel_without_a_reprojection_says_so(hub):
    hub.apply({"panels": {"new:e": {"type": "reproj"}}})
    pid = [k for k, p in hub.scene.state["panels"].items() if p["type"] == "reproj"][0]
    assert hub.render_panel(pid, 480, 360).png
    assert hub.describe(pid)["recon"] is None


def test_refusals_dry_run_and_redo(hub):
    with pytest.raises(TomoHubError) as e:
        hub.run_job("reproject", {})
    assert e.value.code == "no_recon"
    rid = hub.run_job("reconstruct", {"backend": "numpy", "destripe": 0})["id"]
    wait(hub, rid)
    dry = hub.run_job("reproject", {"recon": rid, "backend": "numpy", "dry_run": True})
    assert dry["dry_run"] and dry["plan"]["views"] == 240 and dry["plan"]["shape"] == [240, 6, W] and "held-out" in dry["caveat"]
    with pytest.raises(TomoHubError) as e:
        hub.run_job("reproject", {"recon": rid, "backend": "numpy", "colour": 1})
    assert e.value.code == "unknown_parameter"
    with pytest.raises(TomoHubError) as e:
        hub.run_job("reproject", {"recon": rid, "backend": "numpy", "views": "some"})
    assert e.value.code == "invalid_value"
    out = hub.run_job("reproject", {"recon": rid, "backend": "numpy"})
    wait(hub, out["id"])
    with pytest.raises(TomoHubError) as e:
        hub.run_job("reproject", {"recon": rid, "backend": "numpy"})
    assert e.value.code == "exists" and "force" in e.value.hint
    with pytest.raises(TomoHubError) as e:
        hub.run_job("reproject", {"recon": rid, "backend": "numpy", "resume": True})
    assert e.value.code == "already_done"
    assert wait(hub, hub.run_job("reproject", {"recon": rid, "backend": "numpy", "force": True})["id"])["state"] == "done"
    with pytest.raises(TomoHubError) as e:
        hub.analyze("reprojection", params={"recon": "r9"})
    assert e.value.code == "no_reprojection"


def test_too_heavy_for_cpu_and_resume_after_an_interruption(hub, monkeypatch):
    rid = hub.run_job("reconstruct", {"backend": "numpy", "destripe": 0})["id"]
    wait(hub, rid)
    monkeypatch.setattr("tomohub.reproject.CPU_SECONDS_PER_VOXEL_VIEW", 1.0)
    with pytest.raises(TomoHubError) as e:
        hub.run_job("reproject", {"recon": rid, "backend": "numpy"})
    assert e.value.code == "too_heavy_for_cpu"
    monkeypatch.undo()
    out = hub.run_job("reproject", {"recon": rid, "backend": "numpy", "block_gb": 1e-6})   # one row per block
    jid = out["id"]
    hub.jobs_info("cancel", jid)
    p = wait(hub, jid)
    if p["state"] == "cancelled":                                                           # cancelled between blocks: resume completes it
        again = hub.run_job("reproject", {"recon": rid, "backend": "numpy", "resume": True, "block_gb": 1e-6})
        p = wait(hub, again["id"])
    assert p["state"] == "done"
    st = reproject.read_stats(f"{hub.scan.workspace.root}/recons/{rid}")
    assert st["overall"]["relative_rms"] < 0.06 and len(st["per_row"]["rms"]) == 6


def test_a_dead_worker_is_noticed(hub):
    rid = hub.run_job("reconstruct", {"backend": "numpy", "destripe": 0})["id"]
    wait(hub, rid)
    rdir = f"{hub.scan.workspace.root}/recons/{rid}"
    import os
    os.makedirs(rdir + "/reproj")
    json.dump({"state": "running", "pid": 999999}, open(rdir + "/reproj/status.json", "w"))
    p = hub.jobs_info("poll", f"reproj:{rid}")
    assert p["state"] == "interrupted" and "resume" in p["error"]


# ---- the browser
pw = pytest.importorskip("playwright.sync_api")


@pytest.fixture
def rserver(tmp_path):
    import os
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", "/myhome/tt_viewer/.browsers")
    from test_e2e import free_port, http, start, stop
    spec, info = make_phantom_scan(str(tmp_path / "data" / "ph"), n_proj=90, shape=(4, 64), centre=31.4, disks=DISKS, stop=360.0, endpoint=False)
    ws, ui, mp = tmp_path / "ws", free_port(), free_port()
    h = Hub(str(ws), read_roots=[str(tmp_path)])
    h.open_scan("ph", spec=spec); h.apply({"sources": {"scan": {"workspace": "ph"}}}); h.scan_edit({"rotation_centre": {"column": 31.4}})
    rid = h.run_job("reconstruct", {"backend": "numpy", "destripe": 0})["id"]; wait(h, rid)
    wait(h, h.run_job("reproject", {"recon": rid, "backend": "numpy"})["id"])
    proc = start(ws, tmp_path / "data", ui, mp, tmp_path / "s.log")
    http(ui, "apply", {"patch": {"sources": {"scan": {"workspace": "ph"}}, "panels": {"new:e": {"type": "reproj"}}}})
    yield ui
    stop(proc)


def test_the_projection_error_panel_in_the_browser_follows_the_projection(rserver):
    from test_e2e import http
    ui = rserver
    with pw.sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1400, "height": 1000}); errors = []
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None); pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(f"http://127.0.0.1:{ui}/")
        pg.wait_for_function("(() => { const i = document.querySelector('img[data-click=p1]'); return i && i.complete && i.naturalWidth > 0; })()", timeout=15000)
        assert "projection error" in pg.evaluate("document.querySelector('[data-title=p1]').textContent") and "r1" in pg.evaluate("document.querySelector('[data-title=p1]').textContent")
        assert pg.evaluate("getComputedStyle(document.querySelector('#kp1')).display") == "block"            # the dashed current-projection marker over the curve
        pg.select_option("[data-show=p1]", "image"); time.sleep(1.2)
        assert json.loads(http(ui, "state")[2])["scene"]["panels"]["p1"]["params"]["show"] == "image"
        src1 = pg.evaluate("document.querySelector('img[data-click=p1]').src")
        http(ui, "apply", {"patch": {"global": {"projection": 17}}})
        pg.wait_for_function("(s) => document.querySelector('img[data-click=p1]').src !== s", arg=src1, timeout=8000)
        assert "projection 17" in pg.evaluate("document.querySelector('[data-title=p1]').textContent")
        assert not errors, errors
        b.close()
