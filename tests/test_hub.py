import copy
import io
import json
import time

import numpy as np
import pytest
from PIL import Image

from tomohub.errors import TomoHubError
from tomohub.hub import Hub


@pytest.fixture
def hub(tmp_path, synth):
    spec, info = synth
    h = Hub(workspace_root=str(tmp_path / "ws"), scene_path=str(tmp_path / "scene.json"), read_roots=[str(tmp_path), spec["source"]["path"]])
    h.info = info
    h.spec = copy.deepcopy(spec)
    h.open_scan("synth", spec=h.spec)
    h.apply({"sources": {"scan": {"workspace": "synth"}}})
    return h


def png_size(b):
    return Image.open(io.BytesIO(b)).size


def test_open_scan_and_status(hub):
    st = hub.status()
    assert st["scan"]["n_projections"] == 48 and st["scene"]["sources"]["scan"] == {"workspace": "synth"} and st["jobs"] == []


def test_apply_without_workspace_says_what_to_do(tmp_path):
    h = Hub(workspace_root=str(tmp_path / "ws"))
    with pytest.raises(TomoHubError) as e:
        h.apply({"sources": {"scan": {"workspace": "nope"}}})
    assert e.value.code == "no_workspace" and "open_scan" in e.value.hint


def test_open_scan_refuses_paths_outside_the_roots(tmp_path):
    h = Hub(workspace_root=str(tmp_path / "ws"), read_roots=[str(tmp_path / "ok")])
    with pytest.raises(TomoHubError) as e:
        h.open_scan("x", path="/etc")
    assert e.value.code == "path_not_allowed"


def test_scan_edit_validates_logs_and_keeps_history(hub):
    bad = hub.info["bad_bright"]
    r = hub.scan_edit({"selection": [{"op": "drop", "indices": [bad]}]}, note="beam flash")
    assert r["changed"] == ["selection"] and r["scan"]["selection"]["n_selected"] == 47
    log = hub.scan.spec["log"]
    assert log[-1]["note"] == "beam flash" and log[-1]["author"] == "agent"
    import os
    assert len(os.listdir(os.path.join(hub.scan.workspace.root, "history"))) == 1
    before = json.dumps(hub.scan.spec, sort_keys=True)
    for patch, code in [({"selection": [{"op": "drop", "indices": [999]}]}, "index_out_of_range"),
                        ({"detector_mask": {"pixels": [[99, 0]]}}, "pixel_out_of_range"),
                        ({"source": {"kind": "tiff_folder"}}, "unknown_key"),
                        ({"angles": {"kind": "list", "values": [1, 2]}}, "angle_count")]:
        with pytest.raises(TomoHubError) as e:
            hub.scan_edit(patch)
        assert e.value.code == code and e.value.hint
    assert json.dumps(hub.scan.spec, sort_keys=True) == before          # nothing written by the failed edits


def test_a_selection_edit_marks_the_panel_and_the_probe(hub):
    hub.apply({"panels": {"new:a": {"type": "projection"}}})
    bad = hub.info["bad_bright"]
    hub.scan_edit({"selection": [{"op": "drop", "indices": [bad]}]})
    hub.apply({"global": {"projection": bad}})
    assert hub.probe("p1", {"pixel": [3, 3]})["in_selection"] is False
    assert hub.describe("p1")["in_selection"] is False


def test_proposed_scan_must_be_confirmed(tmp_path, synth):
    import shutil
    spec, info = synth
    folder = str(tmp_path / "s"); shutil.copytree(spec["source"]["path"], folder)
    open(f"{folder}/x.log", "w").write(f"Number of projections : {info['n_proj']}\nNumber of darks : 4\nNumber of flats : 6\nAngular step [deg] : 3.75\n")
    h = Hub(workspace_root=str(tmp_path / "ws"), read_roots=[str(tmp_path)])
    r = h.open_scan("p", path=folder)
    assert r["proposed"] and r["evidence"]
    h.apply({"sources": {"scan": {"workspace": "p"}}})
    assert h.status()["scan_proposed"] is True
    h.scan_edit({"confirmed": True})
    assert h.status()["scan_proposed"] is False


@pytest.mark.parametrize("ptype,params", [("projection", {}), ("sinogram", {"row": 10, "projection_stride": 2}), ("frame_stats", {"log": True})])
def test_snapshots_have_the_requested_size(hub, ptype, params):
    hub.apply({"panels": {"new:a": {"type": ptype, "params": params}}})
    for _ in range(100):       # frame statistics are computed in a background job: first a message, then the plot
        r, p = hub.snapshot("p1", 400, 300)
        if not hub.status()["jobs"]:
            break
        time.sleep(0.05)
    r, p = hub.snapshot("p1", 400, 300)
    assert png_size(r.png) == (400, 300) and p["type"] == ptype


def test_frame_stats_job_reports_progress_then_plots(hub):
    hub.apply({"panels": {"new:a": {"type": "frame_stats"}}})
    hub.snapshot("p1")
    for _ in range(200):
        if not hub.status()["jobs"]:
            break
        time.sleep(0.05)
    d = hub.describe("p1")
    assert hub.info["bad_bright"] in d["outliers"]["mean"] and "proposals" in d["note"]


def test_click_on_frame_stats_and_sinogram_sets_the_projection(hub):
    hub.apply({"panels": {"new:a": {"type": "sinogram"}, "new:b": {"type": "frame_stats"}}})
    for _ in range(200):
        hub.render_panel("p2")
        if not hub.status()["jobs"]:
            break
        time.sleep(0.05)
    r = hub.render_panel("p1", 480, 360)
    b = r.axes["sino"]["bbox"]
    fx, fy = (b[0] + b[2]) / 2, 1 - (b[3] - (b[3] - b[1]) * 0.25)   # a quarter of the way down from the top of the axes
    patch = hub.click("p1", fx, fy)
    assert 0 <= patch["global"]["projection"] < 48 and abs(patch["global"]["projection"] - 12) <= 1
    r2 = hub.render_panel("p2", 480, 360)
    b = r2.axes["stats"]["bbox"]
    patch = hub.click("p2", b[0] + 0.5 * (b[2] - b[0]), 0.5)
    assert abs(patch["global"]["projection"] - 24) <= 2
    assert hub.click("p2", 0.001, 0.001) is None            # outside the axes


def test_probe_matches_the_display_modes(hub):
    hub.apply({"panels": {"new:a": {"type": "projection"}}, "global": {"projection": 5}})
    pr = hub.probe("p1", {"pixel": [10, 20]})
    scan = hub.scan
    assert pr["attenuation"] == pytest.approx(float(scan.image(5, "attenuation")[10, 20]), abs=1e-5)
    assert pr["raw_counts"] == float(scan.raw(5)[10, 20])
    with pytest.raises(TomoHubError) as e:
        hub.probe("p1", {"pixel": [999, 0]})
    assert e.value.code == "bad_target"


def test_hot_pixel_proposal_then_mask_changes_the_image(hub):
    h = hub.analyze("hot_pixels")
    assert {tuple(p) for p in hub.info["hot"]} <= {tuple(p) for p in h["pixels"]}
    a0 = hub.scan.image(3, "counts")
    hub.scan_edit({"detector_mask": {"pixels": hub.info["hot"]}}, note="the two planted hot pixels")
    a1 = hub.scan.image(3, "counts")
    r, c = hub.info["hot"][0]
    assert a0[r, c] > 4000 and a1[r, c] < 1100


def test_tile_u8_window(hub):
    t = hub.tile_u8(5, "attenuation", "mean", 0.0, 1.0)
    assert t.dtype == np.uint8 and t.shape == tuple(hub.scan.shape)


def test_plot_panel_checks_inline_limit_and_draws(hub):
    spec = {"type": "line", "series": [{"label": "a", "x": [0, 1, 2], "y": [1, 4, 9]}], "title": "t"}
    hub.apply({"panels": {"new:a": {"type": "plot", "params": {"spec": spec}}}})
    assert png_size(hub.snapshot("p1", 300, 200)[0].png) == (300, 200)
    with pytest.raises(TomoHubError) as e:
        hub.apply({"panels": {"new:b": {"type": "plot", "params": {"spec": {"type": "line", "series": [{"y": list(range(6000))}]}}}}})
    assert e.value.code == "too_much_inline_data" and "npz" in e.value.hint


def test_switching_display_mode_does_not_reread_the_projections(hub):
    """The sinogram row and the range sample are read once as counts; each Display mode is applied to the cached counts."""
    hub.apply({"panels": {"new:a": {"type": "sinogram"}, "new:b": {"type": "projection"}}})
    calls = []
    real = hub.scan.raw
    hub.scan.raw = lambda i: (calls.append(i), real(i))[1]
    for mode in ("counts", "corrected", "attenuation"):
        hub.apply({"global": {"mode": mode}})
        hub.render_panel("p1"); hub.render_panel("p2")
    n_first = len(calls)
    for mode in ("counts", "corrected", "attenuation", "counts"):
        hub.apply({"global": {"mode": mode}})
        hub.render_panel("p1"); hub.render_panel("p2")
    # after the first pass only the single displayed projection is read again per render (p2), nothing for the sinogram or the range sample
    assert len(calls) - n_first == 4


# ---- rotation centre through the hub
@pytest.fixture
def phantom_hub(tmp_path):
    from tomohub.synthetic import make_phantom_scan
    spec, info = make_phantom_scan(str(tmp_path / "ph"), n_proj=181, shape=(9, 128), centre=62.6)
    h = Hub(workspace_root=str(tmp_path / "ws"), scene_path=str(tmp_path / "scene.json"), read_roots=[str(tmp_path)])
    h.info = info
    h.open_scan("ph", spec=spec)
    h.apply({"sources": {"scan": {"workspace": "ph"}}})
    return h


def wait_for(hub, fn, tries=400):
    for _ in range(tries):
        r = fn()
        if "computing" not in r:
            return r
        time.sleep(0.05)
    raise AssertionError("still computing")


def test_analyze_rotation_centre_mirror_and_sweep_agree_with_the_truth(phantom_hub):
    h = phantom_hub
    m = h.analyze("rotation_centre", params={"method": "mirror"})
    assert abs(m["centre"] - 62.6) < 0.35 and m["n_pairs"] >= 1
    s = wait_for(h, lambda: h.analyze("rotation_centre", params={"method": "sweep", "from_col": 58, "to_col": 67, "step": 1, "pad_factor": 1.5, "bin": 1, "n_mosaic": 3}))
    assert abs(s["best"] - 62.6) < 0.4 and not s["at_edge"] and "scan_edit" in s["note"]
    again = h.analyze("rotation_centre", params={"method": "sweep", "from_col": 58, "to_col": 67, "step": 1, "pad_factor": 1.5, "bin": 1, "n_mosaic": 3})
    assert again["best"] == s["best"]                                       # served from the Workspace cache


def test_centre_panel_draws_progress_then_the_sweep_and_the_mirror(phantom_hub):
    h = phantom_hub
    h.apply({"panels": {"new:a": {"type": "centre", "params": {"from_col": 58, "to_col": 67, "step": 1, "pad_factor": 1.5, "bin": 1}},
                        "new:b": {"type": "centre", "params": {"method": "mirror"}}}})
    for _ in range(400):
        r = h.render_panel("p1", 600, 450)
        if "curve" in r.axes:
            break
        time.sleep(0.05)
    assert "curve" in r.axes and png_size(r.png) == (600, 450)
    assert "mirror" in h.render_panel("p2", 600, 450).axes
    assert h.describe("p2")["method"] == "mirror"


def test_committing_the_centre_goes_through_scan_edit_and_is_validated(phantom_hub):
    h = phantom_hub
    out = h.scan_edit({"rotation_centre": {"column": 62.6, "method": "mirror", "evidence": "test"}}, note="commit")
    assert "rotation_centre" in out["changed"] and out["scan"]["rotation_centre"]["column"] == 62.6
    with pytest.raises(TomoHubError):
        h.scan_edit({"rotation_centre": {"column": 500}})
    # a committed centre is the default centre of the next sweep
    spec = h._sweep_spec(h.scan, h._centre_params({}))
    assert spec["candidates"] == "around the committed centre" and spec["centres"][0] == 54.6
    h.scan_edit({"rotation_centre": None})
    assert h.scan.spec.get("rotation_centre") is None


def test_sweep_reports_clear_errors(phantom_hub):
    h = phantom_hub
    with pytest.raises(TomoHubError) as e:
        h.analyze("rotation_centre", params={"method": "sweep", "from_col": 10, "to_col": 120, "step": 0.1})
    assert e.value.code == "too_many_candidates"
    with pytest.raises(TomoHubError) as e:
        h.analyze("rotation_centre", params={"method": "sweep", "from_col": 90, "to_col": 200})
    assert e.value.code == "invalid_value"
