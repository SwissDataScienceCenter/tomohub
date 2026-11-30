"""GPU backend of the centre work (runs on a GPU pod only): astra_torch FBP must agree with the numpy reference, and the sweep must find the same centre."""
import numpy as np
import pytest

from tomohub import centre, recon
from tomohub.synthetic import phantom_sinogram

pytestmark = pytest.mark.gpu
if not recon.astra_available():
    pytest.skip("no CUDA ASTRA here", allow_module_level=True)


def test_astra_fbp_matches_the_numpy_reference_in_shape_amplitude_and_axis():
    w, true = 256, 130.3
    ang = np.arange(0, 180, 0.5)
    sino = phantom_sinogram(ang, w, true, rows=2)
    ref = recon.fbp_rows(sino, ang, true, "ram-lak", 2.0, backend="numpy")
    gpu = recon.fbp_rows(sino, ang, true, "ram-lak", 2.0, backend="astra_torch")
    assert gpu.shape == ref.shape
    inside = recon.disk_mask(w, 0.8)
    for k in range(2):
        cc = np.corrcoef(ref[k][inside], gpu[k][inside])[0, 1]
        assert cc > 0.98, f"row {k}: correlation {cc:.3f} (orientation or scale convention differs)"
        assert abs(gpu[k][inside].mean() / ref[k][inside].mean() - 1) < 0.05


def test_sweep_on_the_gpu_finds_the_same_centre():
    w, true = 256, 130.3
    ang = np.arange(0, 180, 0.5)
    sino = phantom_sinogram(ang, w, true)[:, 0, :]
    cs = np.arange(126.0, 135.01, 1.0)
    g = centre.sweep_row(sino, ang, cs, backend="astra_torch", n_mosaic=0)
    n = centre.sweep_row(sino, ang, cs, backend="numpy", n_mosaic=0)
    assert abs(g["best"] - true) < 0.3 and abs(g["best"] - n["best"]) < 0.3


def test_astra_forward_matches_the_numpy_reference_and_closes_the_loop():
    w, true = 192, 96.3
    disks = ((0.0, 0.0, 0.36, 0.02), (0.12, -0.08, 0.10, 0.06), (-0.14, 0.10, 0.07, -0.012))
    for stop in (180.0, 360.0):
        ang = np.arange(0, stop, 0.5)
        sino = phantom_sinogram(ang, w, true, disks=disks, rows=2)
        vol = recon.fbp_rows(sino, ang, true, backend="numpy")
        ref = recon.forward_rows(vol, ang, true, w, backend="numpy")
        gpu = recon.forward_rows(vol, ang, true, w, backend="astra_torch")
        assert gpu.shape == ref.shape
        assert np.corrcoef(ref.ravel(), gpu.ravel())[0, 1] > 0.995, f"stop {stop}: orientation or axis position differs"
        assert abs((gpu * ref).sum() / (ref ** 2).sum() - 1) < 0.03
        rel = np.sqrt(((gpu - sino) ** 2).mean()) / np.sqrt((sino ** 2).mean())
        assert rel < 0.05, f"stop {stop}: GPU FBP -> GPU re-projection leaves {rel:.3f} of the signal"
        gvol = recon.fbp_rows(sino, ang, true, backend="astra_torch")                   # the whole GPU chain
        rel2 = np.sqrt(((recon.forward_rows(gvol, ang, true, w, backend="astra_torch") - sino) ** 2).mean()) / np.sqrt((sino ** 2).mean())
        assert rel2 < 0.05, f"stop {stop}: {rel2:.3f}"
