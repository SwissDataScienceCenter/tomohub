"""Fourier volumes (M5): the 3D Fourier transform of a Reconstruction, stored as a Volume of its own (`recons/f<k>/volume.npy`, centred: the zero frequency is at index n // 2
of every axis) so that the Slice viewer, the difference viewer and the pyramid work on it unchanged. The Cursor of a Fourier volume is in frequency coordinates
(`meta.json["fourier"]` says how to convert an index to cycles per voxel).

The quantity stored is the log10 of the amplitude |F| / sum(window) (so the zero frequency is the mean of the windowed volume) or the amplitude itself. The volume is
windowed first (Hann by default): a hard edge of the slab would put a bright cross through the spectrum that has nothing to do with the data. Only the half spectrum is
computed (rfftn; the volume is real) and the other half is filled from the symmetry |F(-k)| = |F(k)|, which halves both the time and the memory.

Also here: the azimuthally averaged power spectrum and the ring correlation between two Reconstructions (per spatial frequency, averaged over slices), used by the spectrum panel."""
from __future__ import annotations

import os
import sys
import time
import traceback

import numpy as np

from .errors import TomoHubError
from .recons import read_json, write_json

WINDOWS = ("hann", "tukey", "none")
QUANTITIES = ("log_amplitude", "amplitude")
BYTES_PER_VOXEL = 16.0           # float32 input + complex64 half spectrum + float32 amplitude + working copy
CPU_MAX_GB = 20.0                # the sandbox has a 32 GB limit; a bigger transform is refused unless forced
CPU_SECONDS_PER_VOXEL = 3e-8


def window_1d(n: int, kind: str) -> np.ndarray:
    if kind == "none" or n < 3:
        return np.ones(n, np.float32)
    if kind == "hann":
        return np.hanning(n + 2)[1:-1].astype(np.float32)           # no zero ends: an edge voxel keeps a little weight
    a = 0.25                                                        # tukey: flat in the middle, a cosine taper over a/2 of each end
    t = np.arange(n) / (n - 1)
    w = np.ones(n)
    lo, hi = t < a / 2, t > 1 - a / 2
    w[lo] = 0.5 * (1 + np.cos(2 * np.pi / a * (t[lo] - a / 2)))
    w[hi] = 0.5 * (1 + np.cos(2 * np.pi / a * (t[hi] - 1 + a / 2)))
    return np.maximum(w, 1e-3).astype(np.float32)


def estimate(shape, backend: str = "numpy") -> dict:
    n = int(np.prod(shape))
    return {"voxels": n, "peak_gb": float(f"{n * BYTES_PER_VOXEL / 1e9:.3g}"), "cpu_seconds": int(n * CPU_SECONDS_PER_VOXEL), "backend": backend,
            "output_gb": float(f"{n * 4 / 1e9:.3g}")}


def frequency_info(shape) -> dict:
    """What a Cursor index of a Fourier volume means: frequency f = index - n // 2 in units of 1 / (n voxels), i.e. f / n cycles per voxel (Nyquist 0.5)."""
    return {"zero_index": [int(s) // 2 for s in shape], "cycles_per_voxel_per_index": [1.0 / int(s) for s in shape], "axes": "rows, y, x"}


def _half_amplitude(vol, win, backend: str):
    """|rfftn(vol * window)| / sum(window) as float32 (nz, ny, nx // 2 + 1)."""
    nz, ny, nx = vol.shape
    wz, wy, wx = win
    norm = float(wz.sum() * wy.sum() * wx.sum())
    if backend == "torch":
        import torch
        dev = torch.device("cuda")
        x = torch.from_numpy(np.ascontiguousarray(vol, np.float32)).to(dev)
        x *= torch.from_numpy(wz).to(dev)[:, None, None]
        x *= torch.from_numpy(wy).to(dev)[None, :, None]
        x *= torch.from_numpy(wx).to(dev)[None, None, :]
        f = torch.fft.rfftn(x)
        del x
        a = f.abs()
        del f
        a /= norm
        out = a.cpu().numpy()
        del a
        torch.cuda.empty_cache()
        return out
    import scipy.fft
    x = np.empty(vol.shape, np.float32)
    for z0 in range(0, nz, 16):                                      # windowing chunk by chunk keeps the input a memory map
        x[z0:z0 + 16] = np.asarray(vol[z0:z0 + 16], np.float32) * (wz[z0:z0 + 16, None, None] * wy[None, :, None] * wx[None, None, :])
    f = scipy.fft.rfftn(x, workers=-1)
    del x
    a = np.abs(f)
    del f
    a /= norm
    return a


def to_centred(half: np.ndarray, nx: int, out, quantity: str, chunk: int = 8) -> None:
    """Fill `out` (nz, ny, nx), centred (zero frequency at n // 2), from the half spectrum (nz, ny, nx // 2 + 1) using |F(-k)| = |F(k)|."""
    nz, ny, _ = half.shape
    fz = np.arange(nz) - nz // 2
    fy = np.arange(ny) - ny // 2
    fx = np.arange(nx) - nx // 2
    pos = fx >= 0
    cp = np.nonzero(pos)[0]
    cn = np.nonzero(~pos)[0]
    iy_p, iy_n = fy % ny, (-fy) % ny
    for z0 in range(0, nz, chunk):
        z1 = min(z0 + chunk, nz)
        zp, zn = fz[z0:z1] % nz, (-fz[z0:z1]) % nz
        if len(cp):
            blk = half[zp][:, iy_p][:, :, fx[cp]]
            out[z0:z1, :, cp[0]:cp[-1] + 1] = _q(blk, quantity)
        if len(cn):
            blk = half[zn][:, iy_n][:, :, -fx[cn]]
            out[z0:z1, :, cn[0]:cn[-1] + 1] = _q(blk, quantity)


def _q(a: np.ndarray, quantity: str) -> np.ndarray:
    return np.log10(np.maximum(a, 1e-12)) if quantity == "log_amplitude" else a


def transform(vol, window: str = "hann", quantity: str = "log_amplitude", backend: str = "numpy", out=None) -> np.ndarray:
    """The centred Fourier volume of `vol` (rows, y, x) as float32 (into `out` if given: an array or a memory map)."""
    shape = tuple(int(s) for s in vol.shape)
    win = tuple(window_1d(n, window) for n in shape)
    half = _half_amplitude(vol, win, backend)
    if out is None:
        out = np.empty(shape, np.float32)
    to_centred(half, shape[2], out, quantity)
    return out


def torch_cuda_ok(shape) -> bool:
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        free, _ = torch.cuda.mem_get_info()
        return int(np.prod(shape)) * 12.0 < 0.85 * free
    except Exception:
        return False


# ---------------------------------------------------------------------------------------------------------------- the worker
def run(fdir: str) -> int:
    """python -m tomohub.fourier <dir>: reads recipe.json (kind fourier), writes volume.npy, meta.json, status.json and builds the pyramid."""
    rec = read_json(os.path.join(fdir, "recipe.json"))
    spath, cancel = os.path.join(fdir, "status.json"), os.path.join(fdir, "cancel")
    st = read_json(spath, {})
    st.update(state="running", pid=os.getpid(), error=None)
    st.setdefault("created", time.time())
    write_json(spath, st)
    t0 = time.time()
    try:
        src = np.load(os.path.join(os.path.dirname(fdir), rec["source"], "volume.npy"), mmap_mode="r")
        r0, r1 = rec["rows"]
        y0, y1, x0, x1 = rec["crop"]
        vol = src[r0:r1, y0:y1, x0:x1]
        shape = tuple(int(s) for s in vol.shape)
        backend = "torch" if rec["backend"] in ("auto", "torch") and torch_cuda_ok(shape) else "numpy"
        st.update(backend=backend, total_rows=shape[0])
        write_json(spath, st)
        if os.path.exists(cancel):
            st.update(state="cancelled", seconds=time.time() - t0)
            write_json(spath, st)
            return 0
        out = np.lib.format.open_memmap(os.path.join(fdir, "volume.npy"), mode="w+", dtype=np.float32, shape=shape)
        transform(vol, rec["window"], rec["quantity"], backend, out=out)
        out.flush()
        zs = np.unique(np.linspace(0, shape[0] - 1, min(8, shape[0])).astype(int))
        sample = np.concatenate([np.asarray(out[k, ::4, ::4], np.float32).ravel() for k in zs])
        lo, hi = np.percentile(sample, (1.0, 99.9))
        meta = {"shape": list(shape), "dtype": "float32", "range": [float(lo), float(hi)], "mean": float(sample.mean()), "std": float(sample.std()),
                "axes": "frequency (rows, y, x), zero at n // 2", "backend": backend, "fourier": {"source": rec["source"], "window": rec["window"], "quantity": rec["quantity"],
                                                                                                      **frequency_info(shape)}}
        write_json(os.path.join(fdir, "meta.json"), meta)
        st.update(state="done", done_rows=shape[0], seconds=time.time() - t0, finished=time.time())
        write_json(spath, st)
        try:
            from . import pyramid
            pyramid.build(fdir)
            pyramid.build_x_cache(fdir)
        except Exception as e:
            write_json(os.path.join(fdir, "pyramid", "pyramid.json"), {"state": "failed", "error": f"{type(e).__name__}: {str(e)[:200]}"})
        return 0
    except Exception as e:
        st.update(state="failed", error=f"{type(e).__name__}: {str(e)[:300]}", seconds=time.time() - t0)
        write_json(spath, st)
        traceback.print_exc()
        return 1


# ---------------------------------------------------------------------------------------------------------------- spectra and ring correlation
def _ring_index(ny: int, nx: int, nbins: int):
    fy = np.fft.fftfreq(ny)[:, None]
    fx = np.fft.fftfreq(nx)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)                                   # cycles per voxel, 0 .. 0.707
    b = np.minimum((r / 0.5 * nbins).astype(int), nbins)              # bins up to Nyquist (0.5); the corners fall in the overflow bin
    return b


def _fill_empty(y: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Rings that contain no frequency sample (more rings than the small image has distinct radii) take the value interpolated from their neighbours."""
    ok = count[:len(y)] > 0
    if ok.all() or not ok.any():
        return y
    x = np.arange(len(y))
    return np.interp(x, x[ok], y[ok])


def slice_fft(img: np.ndarray, window: bool = True) -> np.ndarray:
    img = np.asarray(img, np.float32)
    if window:
        img = img * (window_1d(img.shape[0], "hann")[:, None] * window_1d(img.shape[1], "hann")[None, :])
    return np.fft.fft2(img)


def radial_spectrum(slices, nbins: int = 128, window: bool = True) -> dict:
    """Mean power |F|^2 per spatial frequency ring (azimuthal average), averaged over the slices. Frequencies are cycles per voxel, 0 to 0.5."""
    ny, nx = slices[0].shape
    b = _ring_index(ny, nx, nbins)
    acc = np.zeros(nbins + 1)
    cnt = np.bincount(b.ravel(), minlength=nbins + 1).astype(float)
    for s in slices:
        p = np.abs(slice_fft(s, window)) ** 2
        acc += np.bincount(b.ravel(), weights=p.ravel(), minlength=nbins + 1)
    power = _fill_empty((acc / np.maximum(cnt, 1) / len(slices))[:nbins], cnt)
    f = (np.arange(nbins) + 0.5) / nbins * 0.5
    return {"frequency": f, "power": power}


def estimate_shift(slices_a, slices_b, max_frequency: float = 0.2) -> tuple:
    """The in-plane translation (dy, dx) in voxels such that b(x) = a(x - d): phase correlation of the slices (low frequencies only, summed over the slices), peak refined
    to a fraction of a voxel by a parabola through its neighbours. Positive dx = b is a shifted towards larger x."""
    ny, nx = slices_a[0].shape
    cross = np.zeros((ny, nx), complex)
    for sa, sb in zip(slices_a, slices_b):
        cross += slice_fft(sa) * np.conj(slice_fft(sb))
    fy, fx = np.fft.fftfreq(ny)[:, None], np.fft.fftfreq(nx)[None, :]
    keep = np.hypot(fy, fx) <= max_frequency
    c = np.fft.ifft2(np.where(keep, cross / np.maximum(np.abs(cross), 1e-30), 0)).real
    py, px = np.unravel_index(int(np.argmax(c)), c.shape)

    def refine(m1, m0, p1):                                         # parabola vertex through three samples
        den = m1 - 2 * m0 + p1
        return 0.0 if abs(den) < 1e-30 else 0.5 * (m1 - p1) / den
    dy = py + refine(c[(py - 1) % ny, px], c[py, px], c[(py + 1) % ny, px])
    dx = px + refine(c[py, (px - 1) % nx], c[py, px], c[py, (px + 1) % nx])
    wrap = lambda v, n: v - n if v > n / 2 else v
    return -float(wrap(dy, ny)), -float(wrap(dx, nx))         # Fa conj(Fb) = |Fa|^2 exp(+2 pi i f d) puts the peak of its inverse transform at -d


def ring_correlation(slices_a, slices_b, nbins: int = 128, window: bool = True, shift=None) -> dict:
    """Fourier ring correlation of two Reconstructions of the same slices, summed over the slices: Re sum(Fa conj Fb) / sqrt(sum |Fa|^2 sum |Fb|^2) per ring.
    Between two Reconstructions of one object this is the agreement per spatial frequency, not a resolution measure (that needs independent halves)."""
    ny, nx = slices_a[0].shape
    b = _ring_index(ny, nx, nbins).ravel()
    cnt = np.bincount(b, minlength=nbins + 1)
    num = np.zeros(nbins + 1)
    pa = np.zeros(nbins + 1)
    pb = np.zeros(nbins + 1)
    ramp = None
    if shift is not None and (shift[0] or shift[1]):                  # undo the translation b = a(x - d) in the Fourier domain
        ramp = np.exp(2j * np.pi * (np.fft.fftfreq(ny)[:, None] * shift[0] + np.fft.fftfreq(nx)[None, :] * shift[1]))
    for sa, sb in zip(slices_a, slices_b):
        fa, fb = slice_fft(sa, window), slice_fft(sb, window)
        if ramp is not None:
            fb = fb * ramp
        num += np.bincount(b, weights=(fa * np.conj(fb)).real.ravel(), minlength=nbins + 1)
        pa += np.bincount(b, weights=(np.abs(fa) ** 2).ravel(), minlength=nbins + 1)
        pb += np.bincount(b, weights=(np.abs(fb) ** 2).ravel(), minlength=nbins + 1)
    c = _fill_empty((num / np.sqrt(np.maximum(pa * pb, 1e-300)))[:nbins], cnt)
    f = (np.arange(nbins) + 0.5) / nbins * 0.5
    return {"frequency": f, "correlation": c}


def crossing(f: np.ndarray, c: np.ndarray, level: float):
    """The first frequency at which the correlation falls below `level` (linear interpolation), or None if it never does."""
    below = np.nonzero(c < level)[0]
    if len(below) == 0:
        return None
    k = int(below[0])
    if k == 0:
        return float(f[0])
    t = (c[k - 1] - level) / max(c[k - 1] - c[k], 1e-12)
    return float(f[k - 1] + t * (f[k] - f[k - 1]))


if __name__ == "__main__":
    sys.exit(run(sys.argv[1]))
