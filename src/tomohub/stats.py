"""Statistics that help a person or the agent find problems in the Projections. They only report; nothing is excluded or masked here."""
import hashlib
import json
import os

import numpy as np

from . import detmask

QUANTILES = (0.5, 0.95, 0.99, 0.999)


def _key(scan, *parts) -> str:
    src = scan.spec["source"]
    st = os.stat(src["path"])
    raw = json.dumps([src, st.st_size, int(st.st_mtime), scan.spec.get("detector_mask"), *parts], sort_keys=True, default=str)
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def frame_cache_path(scan, mode, pixel_stride, cache_dir):
    return os.path.join(cache_dir, f"framestats_{_key(scan, mode, pixel_stride)}.npz")


def frame_stats(scan, mode="counts", pixel_stride=4, workers=8, cache_dir=None, progress=None, cancelled=None) -> dict:
    """Per projection: mean, quantiles (median, 95, 99, 99.9 percent) and max over a strided sample of pixels, plus the ratio of the maximum
    to the 99th percentile (hot pixels or dead-flash frames). Cached in the Workspace when `cache_dir` is given."""
    path = None
    if cache_dir:
        path = frame_cache_path(scan, mode, pixel_stride, cache_dir)
        if os.path.exists(path):
            d = np.load(path)
            return {k: d[k] for k in d.files}
    from concurrent.futures import ThreadPoolExecutor

    done = [0]

    def one(i):
        if cancelled and cancelled():
            raise InterruptedError("cancelled")
        a = scan.image(i, mode)[::pixel_stride, ::pixel_stride]
        q = np.quantile(a, QUANTILES)
        done[0] += 1
        if progress:
            progress(done[0], scan.n)
        return [a.mean(), *q, a.max()]
    with ThreadPoolExecutor(workers) as ex:
        rows = np.array(list(ex.map(one, range(scan.n))), np.float64)
    out = {"index": np.arange(scan.n), "mean": rows[:, 0], "p50": rows[:, 1], "p95": rows[:, 2], "p99": rows[:, 3], "p999": rows[:, 4], "max": rows[:, 5]}
    out["max_over_p99"] = out["max"] / np.maximum(out["p99"], 1e-9)
    if path:
        np.savez(path, **out)
    return out


def outlier_frames(fs: dict, key="mean", k=5.0) -> dict:
    """Frames whose `key` differs from the running median by more than k robust sigmas (a proposal for a person to look at)."""
    from scipy.ndimage import median_filter
    v = np.asarray(fs[key], float)
    base = median_filter(v, size=9, mode="nearest")
    d = v - base
    sigma = 1.4826 * np.median(np.abs(d - np.median(d))) + 1e-12
    idx = np.flatnonzero(np.abs(d) > k * sigma)
    return {"key": key, "indices": idx.tolist(), "robust_sigma": float(sigma), "deviation": [float(d[i]) for i in idx]}


def sinogram(scan, row: int, mode="attenuation", indices=None, workers=8) -> np.ndarray:
    """One detector row across projections: (n, W)."""
    idx = np.arange(scan.n) if indices is None else np.asarray(indices)
    return scan.read_many(idx, mode=mode, workers=workers, row_slice=row)


def median_projection(scan, n=40, mode="corrected") -> np.ndarray:
    idx = np.linspace(0, scan.n - 1, min(n, scan.n)).astype(int)
    return np.median(scan.read_many(idx, mode=mode), axis=0)


def hot_pixels(scan, n=40, k=6.0) -> dict:
    """Candidates for the Detector mask, from the per-pixel median over evenly spaced projections in the corrected mode."""
    return detmask.hot_pixel_candidates(median_projection(scan, n, "corrected"), k=k)
