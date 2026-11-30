"""Rotation-centre methods on an analytic phantom with a known axis, and the FBP reference against exact values."""
import numpy as np
import pytest

from tomohub import centre, recon
from tomohub.errors import TomoHubError
from tomohub.scan import Scan
from tomohub.synthetic import make_phantom_scan, phantom_sinogram


def test_fbp_reference_reproduces_a_uniform_disk():
    c, mu = 130.3, 0.02
    t = np.arange(256) - c
    p = 2 * mu * np.sqrt(np.clip(60 ** 2 - t ** 2, 0, None))
    img = recon.fbp_row_numpy(np.tile(p, (360, 1)).astype(np.float32), np.arange(360) * 0.5, c, "ram-lak", 2.0)
    assert abs(img[128, 128] - mu) < 5e-4 and abs(img[128, 78] - mu) < 5e-4 and abs(img[10, 10]) < 1e-3     # inside = mu, outside = 0


@pytest.mark.parametrize("filt", recon.FILTERS)
def test_every_filter_keeps_the_mean_level(filt):
    c = 64.0
    p = 2 * 0.05 * np.sqrt(np.clip(20 ** 2 - (np.arange(128) - c) ** 2, 0, None))
    img = recon.fbp_row_numpy(np.tile(p, (180, 1)).astype(np.float32), np.arange(180) * 1.0, c, filt, 1.5)
    assert 0.04 < img[64, 64] < 0.06


def test_destripe_removes_a_constant_column_bias_and_padding_tapers_to_zero():
    rng = np.random.default_rng(0)
    smooth = np.tile(np.linspace(0, 1, 100, dtype=np.float32), (30, 1, 1))
    bias = np.zeros(100, np.float32); bias[40] = 0.5
    out = recon.destripe(smooth + bias, 31)
    assert abs(out[:, 0, 40] - smooth[:, 0, 40]).max() < 0.05
    pd = recon.pad_sinogram(smooth, 20)
    assert pd.shape[-1] == 140 and abs(pd[..., 0]).max() < 0.01 and np.allclose(pd[..., 20:120], smooth)


def test_shift_columns_is_a_subpixel_shift():
    x = np.exp(-0.5 * ((np.arange(200) - 100) / 6.0) ** 2).astype(np.float32)
    y = recon.shift_columns(x[None], 2.5)[0]
    assert abs(np.argmax(y) + 0 - 98) <= 1 and abs(recon.parabolic_peak(np.arange(200.0), y.astype(float)) - 97.5) < 0.1


def test_opposite_pairs_for_180_and_360_degree_scans():
    a180 = np.linspace(0, 180, 181)
    p = centre.opposite_pairs(a180)
    assert (0, 180) in [(i, j) for i, j, _ in p] and len(p) <= 12
    a360 = np.linspace(0, 360, 360, endpoint=False)
    p = centre.opposite_pairs(a360, max_pairs=500)
    assert len(p) == 180 and all(abs(a360[j] - a360[i] - 180) < 1e-9 for i, j, _ in p)


@pytest.mark.parametrize("true", [63.2, 60.0, 66.7])
def test_mirror_finds_the_axis_of_a_phantom(tmp_path, true):
    spec, info = make_phantom_scan(str(tmp_path / "s"), centre=true)
    scan = Scan(spec)
    r = centre.mirror(scan)
    assert abs(r["centre"] - true) < 0.35, r
    assert r["spread_px"] < 0.6 and r["n_pairs"] >= 1


def test_mirror_on_a_360_degree_scan_uses_many_pairs(tmp_path):
    spec, info = make_phantom_scan(str(tmp_path / "s"), n_proj=240, centre=61.4, stop=360.0, endpoint=False)
    r = centre.mirror(Scan(spec), max_pairs=8)
    assert abs(r["centre"] - 61.4) < 0.2 and r["n_pairs"] == 8


def test_mirror_reports_a_tilted_axis(tmp_path):
    spec, info = make_phantom_scan(str(tmp_path / "s"), shape=(15, 128), centre=63.0, tilt_px_per_row=0.3, n_proj=240, stop=360.0, endpoint=False)
    r = centre.mirror(Scan(spec), n_rows=7, max_pairs=8)
    assert abs(r["fit"]["slope_px_per_row"] - 0.3) < 0.05 and abs(r["tilt_deg"] - np.degrees(np.arctan(0.3))) < 3.0


def test_sweep_finds_the_axis_and_the_curve_peaks_there():
    w, true = 128, 63.6
    ang = np.arange(0, 180, 1.0)
    sino = phantom_sinogram(ang, w, true)[:, 0, :]
    cs = np.arange(59.0, 68.01, 1.0)
    r = centre.sweep_row(sino, ang, cs, pad_factor=1.5, bin=1, n_mosaic=3)
    assert abs(r["best"] - true) < 0.4, (r["best"], r["scores"])
    assert abs(r["best_candidate"] - true) <= 0.5 and not r["at_edge"]
    assert r["mosaic"].shape[0] >= 3 and r["mosaic"].shape[1] == 64


def test_sweep_flags_a_peak_at_the_edge_of_the_range():
    w = 128
    ang = np.arange(0, 180, 1.0)
    sino = phantom_sinogram(ang, w, 70.0)[:, 0, :]
    r = centre.sweep_row(sino, ang, np.arange(58.0, 64.01, 1.0), pad_factor=1.5, n_mosaic=0)
    assert r["at_edge"]


def test_rotation_centre_validation():
    assert centre.check_rotation_centre(None, 100) is None
    assert centre.check_rotation_centre({"column": 49.5, "method": "sweep"}, 100)["column"] == 49.5
    for bad in ({"column": 120}, {"column": -1}, {"col": 3}, {"column": 5, "x": 1}, {"column": 5, "tilt_deg": 30}, 7):
        with pytest.raises(TomoHubError):
            centre.check_rotation_centre(bad, 100)
