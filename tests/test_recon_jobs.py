"""Reconstruction jobs: Recipe, worker process, registry, resume/cancel, and the slice panel. The phantom's exact attenuation makes the reconstruction a quantitative test."""
import time

import numpy as np
import pytest

from tomohub import recons
from tomohub.errors import TomoHubError
from tomohub.hub import Hub
from tomohub.synthetic import make_phantom_scan

DISKS = ((0.0, 0.0, 0.34, 0.020), (0.16, -0.10, 0.07, 0.060), (-0.14, 0.14, 0.05, 0.040))
W, TRUE_CENTRE = 96, 47.3


@pytest.fixture
def hub(tmp_path):
    spec, info = make_phantom_scan(str(tmp_path / "ph"), n_proj=181, shape=(6, W), centre=TRUE_CENTRE, disks=DISKS)
    h = Hub(workspace_root=str(tmp_path / "ws"), scene_path=str(tmp_path / "scene.json"), read_roots=[str(tmp_path)])
    h.open_scan("ph", spec=spec)
    h.apply({"sources": {"scan": {"workspace": "ph"}}})
    return h


def wait_done(h, rid, states=("done", "failed", "cancelled", "interrupted"), tries=600):
    for _ in range(tries):
        p = h.jobs_info("poll", rid)
        if p["state"] in states:
            return p
        time.sleep(0.1)
    raise AssertionError(f"{rid} still {p['state']}")


def pixel(vol_slice, x_frac, y_frac):
    n = vol_slice.shape[0]
    c = (n - 1) / 2
    return float(vol_slice[int(round(c + y_frac * W)) - 1:int(round(c + y_frac * W)) + 2, int(round(c + x_frac * W)) - 1:int(round(c + x_frac * W)) + 2].mean())


def test_a_reconstruction_job_reproduces_the_phantoms_attenuation(hub):
    with pytest.raises(TomoHubError) as e:
        hub.run_job("reconstruct", {"backend": "numpy"})
    assert e.value.code == "no_rotation_centre"                                       # no centre committed, none in the Recipe
    hub.scan_edit({"rotation_centre": {"column": TRUE_CENTRE, "method": "known"}})
    dry = hub.run_job("reconstruct", {"backend": "numpy", "dry_run": True})
    assert dry["dry_run"] and dry["estimate"]["volume_shape"] == [6, W, W] and dry["recipe"]["centre_source"] == "scan.rotation_centre"
    out = hub.run_job("reconstruct", {"backend": "numpy", "pad_factor": 2.0, "destripe": 0})
    assert out["id"] == "r1" and out["state"] == "running"
    assert any(j["kind"] == "reconstruct" for j in hub.status()["jobs"]) or hub.jobs_info("poll", "r1")["state"] == "done"
    p = wait_done(hub, "r1")
    assert p["state"] == "done" and p["done_rows"] == p["total_rows"] == 6 and p["meta"]["shape"] == [6, W, W]
    vol = recons.open_volume(hub.scan.workspace.root, "r1")
    z = np.asarray(vol[3])
    assert abs(pixel(z, 0.0, 0.0) - 0.020) < 0.002 and abs(pixel(z, 0.16, -0.10) - 0.080) < 0.012 and abs(pixel(z, -0.14, 0.14) - 0.060) < 0.012
    assert abs(pixel(z, 0.45, 0.45)) < 0.003                                                  # outside the object


def test_a_recipe_centre_overrides_the_scans_and_is_stored_with_the_volume(hub):
    hub.scan_edit({"rotation_centre": {"column": 40.0}})
    out = hub.run_job("reconstruct", {"backend": "numpy", "centre": TRUE_CENTRE, "rows": [2, 4], "destripe": 0})
    p = wait_done(hub, out["id"])
    rec = recons.read_json(recons.recon_dir(hub.scan.workspace.root, out["id"]) + "/recipe.json")
    assert rec["centre"] == TRUE_CENTRE and rec["centre_source"] == "recipe" and rec["rows"] == [2, 4] and len(rec["views"]) == 181 and p["meta"]["shape"] == [2, W, W]
    assert hub.jobs_info("list")["reconstructions"][0]["rows"] == [2, 4]


def test_binning_halves_the_volume(hub):
    out = hub.run_job("reconstruct", {"backend": "numpy", "centre": TRUE_CENTRE, "bin": 2, "destripe": 0})
    p = wait_done(hub, out["id"])
    assert p["meta"]["shape"] == [3, W // 2, W // 2]
    z = np.asarray(recons.open_volume(hub.scan.workspace.root, out["id"])[1])
    n = z.shape[0]
    assert abs(float(z[n // 2 - 1:n // 2 + 1, n // 2 - 1:n // 2 + 1].mean()) - 0.040) < 0.006      # attenuation per binned voxel doubles


def test_too_heavy_for_cpu_is_refused_unless_forced(hub, monkeypatch):
    monkeypatch.setattr("tomohub.recipe.CPU_SECONDS_PER_PIXEL_VIEW", 1e-3)
    with pytest.raises(TomoHubError) as e:
        hub.run_job("reconstruct", {"backend": "numpy", "centre": TRUE_CENTRE})
    assert e.value.code == "too_heavy_for_cpu" and "force_cpu" in e.value.hint
    assert hub.run_job("reconstruct", {"backend": "numpy", "centre": TRUE_CENTRE, "dry_run": True, "force_cpu": True})["dry_run"]


def test_cancel_and_resume_give_the_same_volume_as_an_uninterrupted_job(hub):
    ref = hub.run_job("reconstruct", {"backend": "numpy", "centre": TRUE_CENTRE, "destripe": 0, "block_gb": 0.0001})
    wait_done(hub, ref["id"])
    ws = hub.scan.workspace.root
    full = np.array(recons.open_volume(ws, ref["id"]))
    # an interrupted job: only some blocks were done when the worker died
    job = hub.run_job("reconstruct", {"backend": "numpy", "centre": TRUE_CENTRE, "destripe": 0, "block_gb": 0.0001})
    hub.jobs_info("cancel", job["id"])
    p = wait_done(hub, job["id"], states=("cancelled", "done", "interrupted", "failed"))
    if p["state"] == "done":                                   # too fast to cancel: simulate the interruption by dropping the last block
        st = recons.read_status(ws, job["id"]); st.update(state="interrupted", done_blocks=st["done_blocks"][:-1]); recons.write_json(f"{recons.recon_dir(ws, job['id'])}/status.json", st)
        v = np.lib.format.open_memmap(f"{recons.recon_dir(ws, job['id'])}/volume.npy", mode="r+"); v[-1] = 0; v.flush(); del v
    again = hub.run_job("reconstruct", {"resume": job["id"]})
    assert again["id"] == job["id"]
    p = wait_done(hub, job["id"])
    assert p["state"] == "done"
    assert np.allclose(np.array(recons.open_volume(ws, job["id"])), full, atol=1e-6)
    with pytest.raises(TomoHubError) as e:
        hub.run_job("reconstruct", {"resume": job["id"]})
    assert e.value.code == "already_done"


def test_a_worker_that_dies_is_reported_and_a_bad_recipe_is_refused(hub):
    with pytest.raises(TomoHubError) as e:
        hub.run_job("reconstruct", {"centre": 500.0})
    assert e.value.code == "out_of_range"
    with pytest.raises(TomoHubError) as e:
        hub.run_job("reconstruct", {"centre": 40.0, "rows": [4, 2]})
    assert e.value.code == "invalid_value"
    with pytest.raises(TomoHubError):
        hub.run_job("reconstruct", {"centre": 40.0, "filter": "nope"})
    with pytest.raises(TomoHubError) as e:
        hub.run_job("anneal", {})
    assert e.value.code == "bad_job"
    out = hub.run_job("reconstruct", {"backend": "astra_torch", "centre": 40.0, "destripe": 0})          # no CUDA here: the worker must fail loudly, not hang
    p = wait_done(hub, out["id"])
    assert p["state"] == "failed" and p["error"] and p["log_tail"]


def test_the_slice_panel_shows_the_volume_and_describes_it(hub):
    hub.apply({"panels": {"new:s": {"type": "slice"}}})
    assert hub.render_panel("p1", 500, 400).axes == {}                                    # no finished Reconstruction: a message
    out = hub.run_job("reconstruct", {"backend": "numpy", "centre": TRUE_CENTRE, "destripe": 0})
    wait_done(hub, out["id"])
    r = hub.render_panel("p1", 500, 400)
    assert "image" in r.axes and r.range and r.range[0] < r.range[1]
    d = hub.describe("p1")
    assert d["recon"] == "r1" and d["shape"] == [6, W, W] and d["plane"]["max"] > 0.01
    hub.apply({"panels": {"p1": {"params": {"axis": "x", "index": 40}}}})
    assert "image" in hub.render_panel("p1", 500, 400).axes
    hub.apply({"panels": {"p1": {"params": {"index": 5000}}}})
    assert hub.render_panel("p1", 500, 400).axes == {}                                    # out-of-range index: a message, not an error
    assert hub.scene.state["panels"]["p1"]["link"] == {}                                  # a slice does not join the projections' range group
