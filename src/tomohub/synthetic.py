"""A tiny synthetic Scan for tests: a TIFF folder (darks, flats, projections, trailing flats) with known attenuation, two bad frames and two hot
pixels. No real data lives in the repository."""
import os

import numpy as np

from .scan import new_spec

DARK, FLAT = 100.0, 1000.0


def mu_image(i: int, n: int, shape) -> np.ndarray:
    """Known attenuation of projection i: a bar that turns with the angle plus a fixed blob."""
    h, w = shape
    x = np.arange(w, dtype=np.float32)[None, :]
    y = np.arange(h, dtype=np.float32)[:, None]
    th = np.pi * i / n
    c = (w - 1) / 2 + 0.25 * w * np.cos(th)
    bar = 0.8 * np.exp(-((x - c) ** 2) / (2 * (0.05 * w) ** 2)) * np.ones_like(y)
    blob = 0.5 * np.exp(-(((x - w / 2) ** 2) + ((y - h / 2) ** 2)) / (2 * (0.08 * w) ** 2))
    return (bar + blob).astype(np.float32)


def make_tiff_scan(folder: str, n_proj=48, shape=(24, 40), n_dark=4, n_flat=6, n_trailing=3, bad_bright=17, bad_dropped=30, hot=((5, 7), (12, 30))):
    import tifffile
    os.makedirs(folder, exist_ok=True)
    k = 0

    def save(a):
        nonlocal k
        tifffile.imwrite(os.path.join(folder, f"scan_{k:05d}.tif"), np.clip(np.rint(a), 0, 65535).astype(np.uint16))
        k += 1
    ones = np.ones(shape, np.float32)
    for _ in range(n_dark):
        save(DARK * ones)
    for _ in range(n_flat):
        save(FLAT * ones)
    for i in range(n_proj):
        p = DARK + (FLAT - DARK) * np.exp(-mu_image(i, n_proj, shape))
        if i == bad_bright:
            p = DARK + 1.5 * (p - DARK)
        if i == bad_dropped:
            p = DARK + 0.02 * (p - DARK)
        for r, c in hot:
            p[r, c] += 5000.0
        save(p)
    for _ in range(n_trailing):
        save(FLAT * ones)
    src = {"kind": "tiff_folder", "path": folder, "pattern": "*.tif", "darks": [0, n_dark], "flats": [n_dark, n_dark + n_flat],
           "projections": [n_dark + n_flat, n_dark + n_flat + n_proj], "trailing_flats": [n_dark + n_flat + n_proj, k]}
    spec = new_spec("synthetic", src, angles={"kind": "linspace", "start": 0.0, "stop": 180.0, "endpoint": False})
    return spec, {"n_proj": n_proj, "shape": shape, "bad_bright": bad_bright, "bad_dropped": bad_dropped, "hot": list(hot)}


# ---------------------------------------------------------------- an analytic CT phantom with a KNOWN rotation centre (for the centre methods)
DISKS = ((0.0, 0.0, 0.55, 0.020), (0.22, -0.10, 0.12, 0.060), (-0.18, 0.16, 0.09, -0.012), (0.05, 0.28, 0.06, 0.050))   # (x, y, radius, mu) as fractions of the width


def phantom_sinogram(angles_deg, width, centre, disks=DISKS, rows=1, row_scale=0.0):
    """Exact parallel-beam line integrals of uniform disks: p(theta, t) = 2 mu sqrt(R^2 - (t - (x cos + y sin))^2). Returns (V, rows, width).
    `row_scale` shrinks the disks away from the middle row (a crude 3D object); `centre` may be a function of the row (an axis tilt)."""
    th = np.deg2rad(np.asarray(angles_deg, float))[:, None]
    out = np.zeros((len(th), rows, width), np.float32)
    for r in range(rows):
        c = centre(r) if callable(centre) else centre
        t = (np.arange(width, dtype=float) - c)[None, :]
        shrink = 1.0 - row_scale * abs(r - (rows - 1) / 2) / max(rows, 1)
        for x, y, rad, mu in disks:
            x, y, rad = x * width, y * width, rad * width * shrink
            d = t - (x * np.cos(th) + y * np.sin(th))
            out[:, r, :] += (2 * mu * np.sqrt(np.clip(rad ** 2 - d ** 2, 0, None))).astype(np.float32)
    return out


def make_phantom_scan(folder: str, n_proj=181, shape=(9, 128), centre=63.2, stop=180.0, endpoint=True, tilt_px_per_row=0.0, disks=DISKS):
    """A TIFF-folder Scan of the phantom with the rotation axis at detector column `centre` (optionally drifting with the row: an axis tilt)."""
    import tifffile
    os.makedirs(folder, exist_ok=True)
    h, w = shape
    angles = np.linspace(0.0, stop, n_proj, endpoint=endpoint)
    sino = phantom_sinogram(angles, w, lambda r: centre + tilt_px_per_row * (r - (h - 1) / 2), disks, rows=h)
    k = 0

    def save(a):
        nonlocal k
        tifffile.imwrite(os.path.join(folder, f"scan_{k:05d}.tif"), np.clip(np.rint(a), 0, 65535).astype(np.uint16))
        k += 1
    ones = np.ones(shape, np.float32)
    for _ in range(2):
        save(DARK * ones)
    for _ in range(3):
        save(FLAT * ones)
    for i in range(n_proj):
        save(DARK + (FLAT - DARK) * np.exp(-sino[i]))
    src = {"kind": "tiff_folder", "path": folder, "pattern": "*.tif", "darks": [0, 2], "flats": [2, 5], "projections": [5, 5 + n_proj]}
    spec = new_spec("phantom", src, angles={"kind": "linspace", "start": 0.0, "stop": stop, "endpoint": endpoint})
    return spec, {"n_proj": n_proj, "shape": shape, "centre": centre, "tilt_px_per_row": tilt_px_per_row}
