import copy

import numpy as np
import pytest

from tomohub import detmask, display, selection, stats
from tomohub.errors import TomoHubError
from tomohub.scan import Scan, propose_tiff_folder
from tomohub.synthetic import DARK, FLAT, mu_image


# ---- Selection
def test_selection_default_is_all():
    assert selection.resolve(None, 10).tolist() == list(range(10))
    assert selection.resolve([], 10).tolist() == list(range(10))


def test_selection_drop_one_and_parity():
    assert selection.resolve([{"op": "drop", "indices": [3]}], 6).tolist() == [0, 1, 2, 4, 5]
    assert selection.resolve([{"op": "keep", "parity": "odd"}], 8).tolist() == [1, 3, 5, 7]
    assert selection.resolve([{"op": "keep", "parity": "even"}, {"op": "drop", "indices": [0, 4]}], 8).tolist() == [2, 6]


def test_selection_odd_and_even_partition_the_scan():
    n = 37
    odd = selection.resolve([{"op": "keep", "parity": "odd"}], n)
    even = selection.resolve([{"op": "keep", "parity": "even"}], n)
    assert sorted(odd.tolist() + even.tolist()) == list(range(n))


def test_selection_range_every_and_angle_window():
    n = 12
    ang = np.linspace(0, 360, n, endpoint=False)
    assert selection.resolve([{"op": "keep", "range": [2, 10, 4]}], n).tolist() == [2, 6]
    assert selection.resolve([{"op": "keep", "every": 5}], n).tolist() == [0, 5, 10]
    assert selection.resolve([{"op": "keep", "angle_window": [0, 90]}], n, ang).tolist() == [0, 1, 2]
    assert selection.resolve([{"op": "keep", "angle_window": [300, 60]}], n, ang).tolist() == [0, 1, 10, 11]  # wraps through 0


@pytest.mark.parametrize("expr,code", [
    ([{"op": "drop", "indices": [99]}], "index_out_of_range"),
    ([{"op": "zap", "indices": [1]}], "bad_op"),
    ([{"op": "keep"}], "bad_selector"),
    ([{"op": "keep", "indices": [1], "parity": "odd"}], "bad_selector"),
    ([{"op": "keep", "parity": "third"}], "bad_parity"),
    ([{"op": "keep", "angle_window": [0, 90]}], "no_angles"),
    ("odd", "bad_selection"),
])
def test_selection_errors_say_what_would_work(expr, code):
    with pytest.raises(TomoHubError) as e:
        selection.resolve(expr, 10)
    assert e.value.code == code and e.value.hint


# ---- Display modes against a hand calculation
def test_display_modes_hand_calculation():
    dark = np.full((2, 2), 100.0, np.float32)
    flat = np.full((2, 2), 1100.0, np.float32)
    p = np.array([[100 + 1000 * np.exp(-1.0), 1100], [600, 100 + 1000 * np.exp(-3.0)]], np.float32)
    assert np.allclose(display.apply("counts", p, dark, flat), p)
    t = display.apply("corrected", p, dark, flat)
    assert np.allclose(t, [[np.exp(-1.0), 1.0], [0.5, np.exp(-3.0)]], atol=1e-5)
    assert np.allclose(display.apply("attenuation", p, dark, flat), [[1.0, 0.0], [np.log(2), 3.0]], atol=1e-4)


def test_attenuation_is_clamped_where_signal_vanishes():
    dark = np.full((1, 1), 100.0, np.float32); flat = np.full((1, 1), 1100.0, np.float32)
    a = display.apply("attenuation", np.array([[90.0]], np.float32), dark, flat)  # below dark
    assert np.isfinite(a).all() and a[0, 0] == pytest.approx(-np.log(display.TRANSMISSION_FLOOR), rel=1e-5)


# ---- Detector mask
def test_mask_build_and_fill():
    m = detmask.build({"pixels": [[1, 1]], "regions": [[3, 5, 3, 5]]}, (8, 8))
    assert m.sum() == 1 + 4 and m[1, 1] and m[3:5, 3:5].all()
    img = np.ones((8, 8), np.float32); img[1, 1] = 1e4; img[3:5, 3:5] = -50
    out = detmask.fill(img, m)
    assert np.allclose(out, 1.0)


def test_mask_out_of_range_errors():
    with pytest.raises(TomoHubError) as e:
        detmask.build({"pixels": [[9, 0]]}, (8, 8))
    assert e.value.code == "pixel_out_of_range"
    with pytest.raises(TomoHubError):
        detmask.build({"regions": [[0, 9, 0, 2]]}, (8, 8))


# ---- Scan reading
def test_scan_layout_and_angles(scan):
    assert scan.n == scan.info["n_proj"] and scan.shape == tuple(scan.info["shape"])
    assert scan.angles[0] == 0 and scan.angles[-1] == pytest.approx(180 * (scan.n - 1) / scan.n)
    assert scan.flat_report()["identical"] is True
    assert np.allclose(scan.dark, DARK) and np.allclose(scan.flat("leading"), FLAT)


def test_image_attenuation_recovers_the_known_mu(scan):
    i = 5   # a clean frame, away from the bad ones; the hot pixels are masked below
    scan.spec["detector_mask"] = {"pixels": scan.info["hot"], "regions": []}
    a = scan.image(i, "attenuation")
    truth = mu_image(i, scan.n, scan.shape)
    good = ~scan.detector_mask
    # uint16 rounding of the counts limits accuracy to about 0.5 / (flat - dark * exp(-mu)) in mu
    assert np.abs(a - truth)[good].max() < 0.01


def test_bad_index_and_mode_errors(scan):
    with pytest.raises(TomoHubError) as e:
        scan.image(10_000)
    assert e.value.code == "index_out_of_range"
    with pytest.raises(TomoHubError) as e:
        scan.image(0, "optical_density")
    assert e.value.code == "bad_mode"


def test_selected_follows_spec(scan):
    scan.spec["selection"] = [{"op": "drop", "indices": [scan.info["bad_bright"], scan.info["bad_dropped"]]}]
    sel = scan.selected()
    assert len(sel) == scan.n - 2 and scan.info["bad_bright"] not in sel
    assert scan.summary()["selection"]["n_selected"] == scan.n - 2


# ---- Statistics find the planted problems (and only report)
def test_frame_stats_flag_the_planted_bad_frames(scan, tmp_path):
    fs = stats.frame_stats(scan, "corrected", pixel_stride=1, cache_dir=str(tmp_path))
    out = stats.outlier_frames(fs, "mean", k=5.0)
    assert scan.info["bad_bright"] in out["indices"] and scan.info["bad_dropped"] in out["indices"]
    assert scan.spec["selection"] == []                      # reporting never changes the Selection
    again = stats.frame_stats(scan, "corrected", pixel_stride=1, cache_dir=str(tmp_path))   # second call is served from the cache
    assert np.array_equal(fs["mean"], again["mean"])


def test_hot_pixel_candidates_find_the_planted_pixels(scan):
    found = {tuple(p) for p in stats.hot_pixels(scan, n=24, k=6.0)["pixels"]}
    assert {tuple(p) for p in scan.info["hot"]} <= found
    assert scan.detector_mask.sum() == 0                     # nothing is masked without being written into the spec


def test_sinogram_shape_and_content(scan):
    s = stats.sinogram(scan, row=scan.shape[0] // 2, mode="attenuation")
    assert s.shape == (scan.n, scan.shape[1])


# ---- Proposal
def test_propose_needs_evidence(tmp_path):
    import tifffile
    tifffile.imwrite(str(tmp_path / "a.tif"), np.zeros((4, 4), np.uint16))
    with pytest.raises(TomoHubError) as e:
        propose_tiff_folder(str(tmp_path))
    assert e.value.code == "cannot_propose" and "half-open" in e.value.hint


def test_propose_from_a_log(synth, tmp_path):
    import shutil
    spec, info = synth
    folder = str(tmp_path / "s"); shutil.copytree(spec["source"]["path"], folder)
    open(f"{folder}/scan.log", "w").write(f"Number of projections : {info['n_proj']}\nNumber of darks : 4\nNumber of flats : 6\nAngular step [deg] : 3.75\nRot Y min position  [deg] : -0.0\n")
    p = propose_tiff_folder(folder)
    assert p["proposed"] and p["source"]["projections"] == [10, 10 + info["n_proj"]] and p["source"]["trailing_flats"] == [10 + info["n_proj"], 10 + info["n_proj"] + 3]
    assert Scan(p).n == info["n_proj"] and p["evidence"]
