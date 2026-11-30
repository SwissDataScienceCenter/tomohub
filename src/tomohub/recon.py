"""Parallel-beam filtered back-projection of single detector rows, as needed by the rotation-centre methods, and the sinogram corrections that
go with it (destripe, cosine-tapered padding; both copied in spirit from sdate's tr_diffusion/reconstruct.py).

Two backends with one interface:
  * `numpy`        a self-contained reference (ramp filter by FFT, pixel-driven back-projection with linear interpolation, threaded over views).
                   Always available; it is what the tests and a CPU-only machine use. Meant for rows and coarse sweeps, not for volumes.
  * `astra_torch`  the project's GPU path (astra_torch.lamino.fbp_reconstruction_masked at laminography angle 0), used when torch and CUDA are present.

Conventions (these are the Rotation centre's definition, see CONTEXT.md):
  * a detector column index is the position of a pixel CENTRE: column 0 is the centre of the first pixel; the image centre is (C - 1) / 2;
  * the Rotation centre is the (fractional) column onto which the rotation axis projects;
  * an angle theta (degrees) puts a point (x, y) of the slice, x to the right and y down, at detector coordinate  t = x cos(theta) + y sin(theta)
    relative to the axis; the reconstructed slice has the axis at its centre pixel ((N - 1) / 2).
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter1d

from .errors import TomoHubError

FILTERS = ("ram-lak", "shepp-logan", "cosine", "hamming", "hann")


# ---------------------------------------------------------------- sinogram corrections
def destripe(atten_vrc: np.ndarray, kernel: int = 31) -> np.ndarray:
    """Remove the angle-invariant per-column bias (rings): the view average minus its smooth trend is subtracted from every view. (V, R, C)."""
    a = np.asarray(atten_vrc, np.float32)
    col_mean = a.mean(axis=0, keepdims=True)
    trend = uniform_filter1d(col_mean, size=int(kernel), axis=-1, mode="reflect")
    return a - (col_mean - trend)


def pad_sinogram(atten_vrc: np.ndarray, pad: int) -> np.ndarray:
    """Extend every view by `pad` columns each side, cosine-tapering the edge value to 0 (no object): the interior-tomography halo fix (pad_factor 2.0)."""
    if pad <= 0:
        return atten_vrc
    t = np.arange(1, pad + 1, dtype=np.float64) / pad
    taper = (0.5 * (1.0 + np.cos(np.pi * t))).astype(atten_vrc.dtype)       # [0] ~ 1 next to the real edge .. [-1] ~ 0
    left = atten_vrc[..., :1] * taper[::-1]
    right = atten_vrc[..., -1:] * taper
    return np.concatenate([left, atten_vrc, right], axis=-1)


def shift_columns(a: np.ndarray, s: float) -> np.ndarray:
    """q(x) = p(x + s) along the last axis, band-limited (phase ramp, edge-replicated padding): moves an axis at column c to c - s without blurring."""
    c = a.shape[-1]
    pad = 48
    x = np.pad(a, [(0, 0)] * (a.ndim - 1) + [(pad, pad)], mode="edge")
    f = np.fft.rfftfreq(c + 2 * pad)
    y = np.fft.irfft(np.fft.rfft(x, axis=-1) * np.exp(2j * np.pi * f * s), n=c + 2 * pad, axis=-1)
    return y[..., pad:pad + c].astype(a.dtype)


# ---------------------------------------------------------------- numpy reference FBP
def _ramp_kernel(n: int, filt: str) -> np.ndarray:
    """Frequency response of the ramp filter times a window, for an FFT length n (pixel spacing 1)."""
    if filt not in FILTERS:
        raise TomoHubError("bad_filter", f"unknown filter {filt!r}", "filter", f"use one of {list(FILTERS)}")
    f = np.fft.rfftfreq(n)                                  # cycles per pixel, 0..0.5
    # spatial-domain Ram-Lak (band-limited ramp), which avoids the DC bias of |f| sampled in frequency
    k = np.zeros(n)
    idx = np.arange(-(n // 2), n - n // 2)
    k[np.abs(idx) % 2 == 1] = -1.0 / (np.pi * idx[np.abs(idx) % 2 == 1]) ** 2
    k[idx == 0] = 0.25
    h = np.fft.rfft(np.fft.ifftshift(k)).real * 2.0
    w = f / 0.5                                             # 0..1
    win = {"ram-lak": np.ones_like(w), "shepp-logan": np.sinc(w / 2), "cosine": np.cos(np.pi * w / 2),
           "hamming": 0.54 + 0.46 * np.cos(np.pi * w), "hann": 0.5 * (1 + np.cos(np.pi * w))}[filt]
    return h * win


def filter_sinogram(sino_vc: np.ndarray, filt: str = "ram-lak") -> np.ndarray:
    v, c = sino_vc.shape
    n = int(2 ** np.ceil(np.log2(2 * c)))
    h = _ramp_kernel(n, filt)
    out = np.fft.irfft(np.fft.rfft(sino_vc.astype(np.float64), n=n, axis=-1) * h, n=n, axis=-1)[:, :c]
    return out.astype(np.float32)


def backproject(filtered_vc: np.ndarray, angles_deg: np.ndarray, axis_col: float, size: int, workers: int | None = None) -> np.ndarray:
    """Pixel-driven back-projection onto a (size, size) grid centred on the axis; the axis is at detector column `axis_col`. float32."""
    v, c = filtered_vc.shape
    ys, xs = np.meshgrid(np.arange(size, dtype=np.float32) - (size - 1) / 2, np.arange(size, dtype=np.float32) - (size - 1) / 2, indexing="ij")
    th = np.deg2rad(np.asarray(angles_deg, np.float64))
    workers = workers or min(16, os.cpu_count() or 1)
    chunks = np.array_split(np.arange(v), workers)

    def part(idx):
        acc = np.zeros((size, size), np.float32)
        for i in idx:
            t = xs * np.float32(np.cos(th[i])) + ys * np.float32(np.sin(th[i])) + np.float32(axis_col)
            i0 = np.floor(t).astype(np.int32)
            w = t - i0
            ok = (i0 >= 0) & (i0 < c - 1)
            i0c = np.clip(i0, 0, c - 2)
            row = filtered_vc[i]
            acc += np.where(ok, row[i0c] * (1 - w) + row[i0c + 1] * w, 0.0)
        return acc

    with ThreadPoolExecutor(workers) as ex:
        acc = sum(ex.map(part, [c_ for c_ in chunks if len(c_)]))
    return acc * np.float32(np.pi / (2 * max(v, 1)) * 1.0)


def fbp_row_numpy(sino_vc, angles_deg, centre, filt="ram-lak", pad_factor=2.0, size=None, view_stride=1):
    """One slice (size, size) from an attenuation sinogram (V, C) whose axis is at detector column `centre`; `size` defaults to C."""
    sino = np.asarray(sino_vc, np.float32)[::view_stride]
    ang = np.asarray(angles_deg)[::view_stride]
    v, c = sino.shape
    pad = int(round((pad_factor - 1.0) * c / 2)) if pad_factor and pad_factor > 1.0 else 0
    p = pad_sinogram(sino[:, None, :], pad)[:, 0, :]
    f = filter_sinogram(p, filt)
    n_rec = c + 2 * pad
    img = backproject(f, ang, centre + pad, n_rec)
    s = size or c
    lo = (n_rec - s) // 2
    return img[lo:lo + s, lo:lo + s]


# ---------------------------------------------------------------- GPU backend (lazy: torch and astra are only on the GPU pod)
def astra_available() -> bool:
    try:
        import torch
        import astra
        return bool(torch.cuda.is_available() and astra.use_cuda())
    except Exception:
        return False


def fbp_rows_astra(sino_vrc, angles_deg, centre, filt="ram-lak", pad_factor=2.0):
    import torch
    from astra_torch.lamino import fbp_reconstruction_masked
    dev = torch.device("cuda")
    v, r, c = sino_vrc.shape
    pad = int(round((pad_factor - 1.0) * c / 2)) if pad_factor and pad_factor > 1.0 else 0
    n = c + 2 * pad
    chunk = max(1, int(1.2e9 // (4 * n * n)), 1)                       # rows per call: bounded GPU and host memory
    chunk = min(chunk, max(1, int(3e8 // (16 * v * n))))
    parts = []
    for r0 in range(0, r, chunk):
        a = shift_columns(np.asarray(sino_vrc[:, r0:r0 + chunk], np.float32), centre - (c - 1) / 2)   # axis -> image centre
        a = np.ascontiguousarray(pad_sinogram(a, pad))
        vol = fbp_reconstruction_masked(torch.from_numpy(a).to(dev), np.asarray(angles_deg), lamino_angle_deg=0.0,
                                        vol_shape=(a.shape[1], n, n), det_spacing_mm=1.0, filter_type=filt, device=dev)
        if vol.dim() == 4:
            vol = vol.squeeze(0)
        parts.append(vol[:, pad:pad + c, pad:pad + c].float().cpu().numpy())
        del vol
        torch.cuda.empty_cache()
    # astra_torch's slice is the numpy reference turned by 90 degrees (measured on the pod, correlation 1.000 after one np.rot90): bring it to the reference orientation
    return np.rot90(np.concatenate(parts, axis=0), 1, axes=(1, 2)).copy()


def fbp_rows(sino_vrc, angles_deg, centre, filt="ram-lak", pad_factor=2.0, backend="auto", size=None, view_stride=1):
    """Slices (R, N, N) from an attenuation stack (V, R, C). `backend`: auto (GPU when available) | numpy | astra_torch."""
    sino_vrc = np.asarray(sino_vrc, np.float32)
    if backend == "auto":
        backend = "astra_torch" if astra_available() else "numpy"
    if backend == "astra_torch":
        return fbp_rows_astra(sino_vrc[::view_stride], np.asarray(angles_deg)[::view_stride], centre, filt, pad_factor)
    if backend != "numpy":
        raise TomoHubError("bad_backend", f"unknown backend {backend!r}", "backend", "use auto, numpy or astra_torch")
    return np.stack([fbp_row_numpy(sino_vrc[:, r, :], angles_deg, centre, filt, pad_factor, size, view_stride) for r in range(sino_vrc.shape[1])])


# ---------------------------------------------------------------- forward projection (re-projection)
def forward_rows_numpy(vol_rnn, angles_deg, axis_col, width, workers=None):
    """Parallel-beam line integrals of slices (R, N, N) at the given angles: pixel-driven (each pixel is split between its two nearest detector bins, the exact
    adjoint of `backproject`), unit pixel and detector spacing, so a uniform disk of value mu gives 2 mu sqrt(r^2 - t^2). The axis (the slice centre) lands on detector
    column `axis_col`; `width` is the detector width. Returns (V, R, width) float32. The reference for tests and small scans; the GPU uses ASTRA."""
    from scipy import sparse
    vol = np.asarray(vol_rnn, np.float32)
    r, n, _ = vol.shape
    flat_t = np.ascontiguousarray(vol.reshape(r, n * n).T)                        # (N^2, R)
    ys, xs = np.meshgrid(np.arange(n, dtype=np.float32) - (n - 1) / 2, np.arange(n, dtype=np.float32) - (n - 1) / 2, indexing="ij")
    xs, ys = xs.ravel(), ys.ravel()
    pix = np.arange(n * n, dtype=np.int32)
    th = np.deg2rad(np.asarray(angles_deg, np.float64))
    out = np.zeros((len(th), r, width), np.float32)
    workers = workers or min(16, os.cpu_count() or 1)

    def one(v):
        t = xs * np.float32(np.cos(th[v])) + ys * np.float32(np.sin(th[v])) + np.float32(axis_col)
        i0 = np.floor(t).astype(np.int32)
        w = (t - i0).astype(np.float32)
        det = np.concatenate([i0, i0 + 1])
        ok = (det >= 0) & (det < width)
        a = sparse.csr_matrix((np.concatenate([1 - w, w])[ok], (det[ok], np.concatenate([pix, pix])[ok])), shape=(width, n * n))
        out[v] = (a @ flat_t).T

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, range(len(th))))
    return out


def forward_rows_astra(vol_rnn, angles_deg, axis_col, width):
    """The same operator on the GPU through ASTRA (FP3D_CUDA, the geometry astra_torch's FBP uses, laminography angle 0). The volume is turned back to astra_torch's
    orientation first (see fbp_rows_astra); the detector is made wide enough for the shifted axis and cropped afterwards."""
    import torch
    from astra_torch.lamino import _AstraLaminoOp, _create_lamino_geometry
    dev = torch.device("cuda")
    vol = np.asarray(vol_rnn, np.float32)
    r, n, _ = vol.shape
    angles = np.asarray(angles_deg, np.float64)
    s = axis_col - (width - 1) / 2
    pad = int(np.ceil(abs(s))) + 4
    wide = width + 2 * pad
    d = pad - s                                        # out[c] = p_wide[c + d]
    d0 = int(np.floor(d))
    chunk = max(1, int(1.0e9 // (4 * max(n * n, len(angles) * wide))))
    out = np.zeros((len(angles), r, width), np.float32)
    for r0 in range(0, r, chunk):
        part = np.ascontiguousarray(np.rot90(vol[r0:r0 + chunk], -1, axes=(1, 2)))
        vol_geom, proj_geom = _create_lamino_geometry((part.shape[0], n, n), (part.shape[0], wide), angles, 0.0, 0.0, 1.0, 1.0)
        op = _AstraLaminoOp(vol_geom, proj_geom, part.shape, part.shape[0], wide, len(angles))
        sino = op.forward(torch.from_numpy(part).to(dev).contiguous()).cpu().numpy()       # (R, V, wide)
        sino = np.ascontiguousarray(sino.transpose(1, 0, 2))
        sino = shift_columns(sino, d - d0)
        out[:, r0:r0 + chunk] = sino[..., d0:d0 + width]
        del sino
        torch.cuda.empty_cache()
    return out


def forward_rows(vol_rnn, angles_deg, axis_col, width, backend="auto"):
    """Re-projection of slices (R, N, N): attenuation sinogram (V, R, width) with the rotation axis on detector column `axis_col`. backend: auto | numpy | astra_torch."""
    if backend == "auto":
        backend = "astra_torch" if astra_available() else "numpy"
    if backend == "astra_torch":
        return forward_rows_astra(vol_rnn, angles_deg, axis_col, width)
    if backend != "numpy":
        raise TomoHubError("bad_backend", f"unknown backend {backend!r}", "backend", "use auto, numpy or astra_torch")
    return forward_rows_numpy(vol_rnn, angles_deg, axis_col, width)


# ---------------------------------------------------------------- sharpness
def disk_mask(n: int, frac: float = 0.9) -> np.ndarray:
    yy, xx = np.mgrid[:n, :n]
    return ((yy - (n - 1) / 2) ** 2 + (xx - (n - 1) / 2) ** 2) <= (frac * n / 2) ** 2


def total_variation_score(img: np.ndarray, sigma: float = 3.0, frac: float = 0.9) -> float:
    """Normalised total variation of the smoothed slice inside the disc. LOW is sharp-and-consistent: a wrong axis doubles edges and raises it. (The raw
    gradient energy of a noisy slice measures noise, not edges: it is flat and alternates with half-pixel interpolation; learned on file_9.)"""
    g = gaussian_filter(img.astype(np.float32), sigma)
    gy, gx = np.gradient(g)
    m = disk_mask(g.shape[0], frac)
    return float(np.hypot(gx[m], gy[m]).mean() / max(np.abs(g[m]).mean(), 1e-12))


def sharpness_score(img: np.ndarray, metric: str = "tv", sigma: float = 3.0) -> float:
    """Higher is better. `tv` = minus the normalised total variation of the smoothed slice; `tenengrad` = gradient energy over image energy."""
    if metric == "tv":
        return -total_variation_score(img, sigma)
    if metric == "tenengrad":
        g = gaussian_filter(img.astype(np.float32), sigma)
        gy, gx = np.gradient(g)
        m = disk_mask(g.shape[0])
        return float(((gx[m] ** 2 + gy[m] ** 2).mean()) / max((g[m] ** 2).mean(), 1e-12))
    raise TomoHubError("bad_metric", f"unknown metric {metric!r}", "metric", "use tv or tenengrad")


def parabolic_peak(x: np.ndarray, y: np.ndarray) -> float:
    """Sub-sample position of the maximum of y(x) from the three points around the largest sample (the sample itself at either end)."""
    k = int(np.argmax(y))
    if k == 0 or k == len(y) - 1:
        return float(x[k])
    a, b, c = y[k - 1], y[k], y[k + 1]
    d = a - 2 * b + c
    return float(x[k]) if d == 0 else float(x[k] + 0.5 * (a - c) / d * (x[1] - x[0]))
