"""Rotation-centre methods. Each returns numbers and its evidence; none of them changes the Scan (a person or the agent commits a result with
scan_edit({"rotation_centre": ...})).

  mirror   Opposite-pair registration. For parallel-beam CT, the projection at theta + 180 deg is the projection at theta mirrored about the axis,
           p(theta + 180)(x) = p(theta)(2c - x). The pair is registered by the cross-correlation of the (high-passed, windowed) first with the flipped
           second, per detector row; the shift gives c. Cheap (a few projections). Unreliable when the object is wider than the field of view
           (the pair shows different parts): the quality numbers and the spread across rows say so, and the sweep is then the better check.
  sweep    One detector row reconstructed at many candidate centres; the best centre is where the slice is sharpest (lowest total variation of the
           smoothed slice, recon.total_variation_score). Needs a reconstruction per candidate, so it works on a binned, view-limited copy.
  com      Centre of mass of the mean transmission profile: only right for an object that is centred on its own axis; a sanity check.

Convention: a centre is a (fractional) detector column, counted from the centre of the first pixel (the image centre is (C - 1) / 2).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from . import recon
from .errors import TomoHubError

CENTRE_KEYS = {"column", "tilt_deg", "method", "evidence"}


def check_rotation_centre(rc, width: int):
    """Validate the Scan's `rotation_centre` entry: null, or {column, [tilt_deg], [method], [evidence]}."""
    if rc is None:
        return None
    if not isinstance(rc, dict) or set(rc) - CENTRE_KEYS or "column" not in rc:
        raise TomoHubError("invalid_value", "rotation_centre needs a column (and may have tilt_deg, method, evidence)", "rotation_centre",
                           'e.g. {"column": 1007.9, "method": "sweep", "evidence": "row 150, TV minimum"}')
    c = rc["column"]
    if isinstance(c, bool) or not isinstance(c, (int, float)) or not 0 <= c <= width - 1:
        raise TomoHubError("out_of_range", f"rotation centre column {c!r} is outside the detector 0..{width - 1}", "rotation_centre.column", f"use 0..{width - 1}")
    t = rc.get("tilt_deg")
    if t is not None and (isinstance(t, bool) or not isinstance(t, (int, float)) or abs(t) > 10):
        raise TomoHubError("invalid_value", "tilt_deg must be a number of degrees within +-10", "rotation_centre.tilt_deg", "an axis tilt of more than a few degrees is a geometry problem, not a centre")
    return rc


# ---------------------------------------------------------------- opposite pairs
def opposite_pairs(angles_deg, tol_deg: float | None = None, max_pairs: int = 12):
    """Pairs (i, j) of projection indices about 180 degrees apart (j partner of i, within tol_deg), spread over the scan. angles may cover 180 or 360 degrees."""
    a = np.asarray(angles_deg, float)
    if len(a) < 2:
        return []
    step = float(np.median(np.abs(np.diff(a)))) or 1.0
    tol = tol_deg if tol_deg is not None else 1.5 * step
    out, seen = [], set()
    for i in range(len(a)):
        d = np.abs(((a - a[i] - 180.0) + 180.0) % 360.0 - 180.0)          # distance of every projection from "180 degrees after i"
        j = int(np.argmin(d))
        if d[j] <= tol and j != i and (min(i, j), max(i, j)) not in seen:
            seen.add((min(i, j), max(i, j)))
            out.append((min(i, j), max(i, j), float(d[j])))
    if len(out) > max_pairs:
        out = [out[k] for k in np.linspace(0, len(out) - 1, max_pairs).astype(int)]
    return out


def _highpass(a: np.ndarray, width: int = 31) -> np.ndarray:
    return a - uniform_filter1d(a, size=width, axis=-1, mode="reflect")


def pair_shift(a: np.ndarray, b: np.ndarray, hp: int = 31):
    """Mirror position of one pair on one row: c such that b(x) = a(2c - x), and the correlation at the optimum. a, b: (C,)."""
    n = len(a)
    win = np.hanning(n)
    fa = _highpass(a.astype(np.float64), hp) * win
    fb = _highpass(b[::-1].astype(np.float64), hp) * win             # b flipped: b_f(u) = a(u + s), s = 2c - (n - 1)
    size = 2 * n
    xc = np.fft.irfft(np.fft.rfft(fa, size) * np.conj(np.fft.rfft(fb, size)), size)      # xc[k] = sum a(u + k) fb(u)
    xc = np.concatenate([xc[size - n + 1:], xc[:n]])                                       # lags -(n-1) .. n-1
    lags = np.arange(-(n - 1), n)
    norm = np.sqrt((fa ** 2).sum() * (fb ** 2).sum()) + 1e-12
    k = int(np.argmax(xc))
    s = recon.parabolic_peak(lags[max(k - 1, 0):k + 2].astype(float), xc[max(k - 1, 0):k + 2]) if 0 < k < len(xc) - 1 else float(lags[k])
    return (s + n - 1) / 2.0, float(xc[k] / norm)


def mirror(scan, rows=None, n_rows: int = 5, max_pairs: int = 6, mode: str = "attenuation", flat: str = "mean") -> dict:
    """Opposite-pair registration over a few rows and pairs. Returns the centre (median over rows of the per-row quality-weighted median over pairs),
    the per-row estimates, their spread, and a straight-line fit of centre against row (the axis tilt)."""
    angles = scan.angles
    if angles is None:
        raise TomoHubError("no_angles", "opposite-pair registration needs angles", "angles", "give the scan's angles with scan_edit")
    if (scan.spec.get("geometry") or {}).get("kind", "parallel") != "parallel":
        raise TomoHubError("not_supported", "the mirror method is for parallel-beam CT; the opposite projection of a laminography scan is not a mirror image", "geometry",
                           "laminography centres are not implemented yet")
    sel = set(scan.selected().tolist())
    pairs = [p for p in opposite_pairs(angles, max_pairs=10 * max_pairs) if p[0] in sel and p[1] in sel][:max_pairs] if max_pairs else []
    if not pairs:
        raise TomoHubError("no_opposite_pairs", "no two selected projections are about 180 degrees apart", "selection",
                           "the scan covers less than 180 degrees or the Selection removed the partners; use the sweep method")
    h, w = scan.shape
    rows = list(rows) if rows else [int(r) for r in np.linspace(0.1 * (h - 1), 0.9 * (h - 1), min(n_rows, h)).round()]
    frames = {}
    for i, j, _ in pairs:
        for k in (i, j):
            if k not in frames:
                frames[k] = scan.image(k, mode, flat)
    per_row, detail = [], []
    for r in rows:
        est, q = [], []
        for i, j, dev in pairs:
            c, rho = pair_shift(frames[i][r], frames[j][r])
            est.append(c); q.append(rho)
        est, q = np.asarray(est), np.asarray(q)
        good = q >= 0.5 * q.max() if q.max() > 0 else np.ones(len(q), bool)
        per_row.append(float(np.median(est[good])))
        detail.append({"row": r, "estimates": [round(float(x), 3) for x in est], "correlation": [round(float(x), 3) for x in q]})
    per_row = np.asarray(per_row)
    centre = float(np.median(per_row))
    out = {"method": "mirror", "centre": centre, "per_row": [{"row": r, "centre": round(float(c), 3)} for r, c in zip(rows, per_row)],
           "spread_px": float(np.max(per_row) - np.min(per_row)), "n_pairs": len(pairs), "pairs": [[i, j, round(d, 3)] for i, j, d in pairs],
           "image_centre": (w - 1) / 2.0, "detail": detail}
    if len(rows) >= 3:
        slope, icpt = np.polyfit(rows, per_row, 1)
        out["tilt_deg"] = float(np.degrees(np.arctan(slope)))
        out["fit"] = {"slope_px_per_row": float(slope), "intercept": float(icpt), "residual_px": float(np.std(per_row - (slope * np.asarray(rows) + icpt)))}
    out["warning"] = ("only one opposite pair: the estimate rests on two projections" if len(pairs) == 1 else None)
    out["note"] = ("a proposal; confirm with the sweep, especially when the object is wider than the detector. "
                   "Commit with scan_edit({\"rotation_centre\": {\"column\": ..., \"method\": \"mirror\"}})")
    return out


def centre_of_mass(scan, row: int | None = None, n: int = 20) -> dict:
    h, w = scan.shape
    r = h // 2 if row is None else int(row)
    idx = scan.selected()[np.linspace(0, len(scan.selected()) - 1, min(n, len(scan.selected()))).astype(int)]
    prof = np.mean([scan.image(int(i), "attenuation")[r] for i in idx], axis=0)
    prof = np.clip(prof - np.percentile(prof, 5), 0, None)
    c = float((prof * np.arange(w)).sum() / max(prof.sum(), 1e-12))
    return {"method": "com", "centre": c, "row": r, "image_centre": (w - 1) / 2.0,
            "note": "only right when the object is centred on its own axis and fits the detector; a sanity check, not an estimate to commit blindly"}


# ---------------------------------------------------------------- sweep
def bin_columns(a: np.ndarray, b: int) -> np.ndarray:
    """Average b neighbouring columns (the last axis); trailing columns that do not fill a bin are dropped."""
    if b <= 1:
        return a
    n = (a.shape[-1] // b) * b
    return a[..., :n].reshape(*a.shape[:-1], n // b, b).mean(-1)


def auto_bin(width: int, gpu: bool = False) -> int:
    """Binning for a sweep: coarse binning biases the peak by up to ~0.5 px (measured on file_4: bin 4 gave 1008.90 on the GPU and 1009.40 in numpy, bin 1 and 2 gave
    1009.20 against the mirror estimate 1009.26), so use the finest that is affordable: up to 2048 columns on a GPU, 512 on the CPU reference."""
    return max(1, int(np.ceil(width / (2048 if gpu else 512))))


def sweep_row(sino_vc, angles_deg, centres, *, filt="ram-lak", pad_factor=2.0, metric="tv", bin=1, sigma=3.0, backend="auto",
              n_mosaic=7, crop_frac=0.5, refine=True, progress=None, cancelled=None) -> dict:
    """Reconstruct one row (attenuation sinogram (V, C), axis candidates in ORIGINAL detector columns) and score each; returns the scores, the best
    centre (parabolic refinement) and a mosaic of crops of the slices at `n_mosaic` evenly spread candidates plus the best."""
    sino = bin_columns(np.asarray(sino_vc, np.float32), bin)
    c_b = sino.shape[1]
    centres = np.asarray(centres, float)
    sig = max(sigma / bin, 1.0)
    scores, crops = [], {}
    keep = set(np.linspace(0, len(centres) - 1, n_mosaic).round().astype(int).tolist()) if n_mosaic else set()
    crop = int(crop_frac * c_b) // 2 * 2
    lo = (c_b - crop) // 2
    imgs = {}
    for k, c in enumerate(centres):
        if cancelled and cancelled():
            raise InterruptedError("cancelled")
        cb = (c + 0.5) / bin - 0.5                                    # column of a pixel centre, in binned columns
        img = recon.fbp_rows(sino[:, None, :], angles_deg, cb, filt, pad_factor, backend=backend)[0]
        scores.append(recon.sharpness_score(img, metric, sig))
        if k in keep:
            imgs[k] = img[lo:lo + crop, lo:lo + crop].astype(np.float32)
        if progress:
            progress(k + 1, len(centres))
    scores = np.asarray(scores)
    best = recon.parabolic_peak(centres, scores)
    kb = int(np.argmax(scores))
    fine_c = fine_s = np.zeros(0)
    if refine and len(centres) >= 3 and 0 < kb < len(centres) - 1:       # a parabola through three coarse points is biased by up to ~0.4 step: look closer around the peak
        step = float(centres[1] - centres[0])
        fine_c = centres[kb] + np.linspace(-step, step, 9)
        fine_s = []
        for c in fine_c:
            if cancelled and cancelled():
                raise InterruptedError("cancelled")
            img = recon.fbp_rows(sino[:, None, :], angles_deg, (c + 0.5) / bin - 0.5, filt, pad_factor, backend=backend)[0]
            fine_s.append(recon.sharpness_score(img, metric, sig))
            if progress:
                progress(len(centres) + len(fine_s), len(centres) + len(fine_c))
        fine_s = np.asarray(fine_s)
        # smooth fit (a parabola by least squares through the 9 points) rather than three-point interpolation
        a2, a1, _ = np.polyfit(fine_c - fine_c[4], fine_s, 2)
        best = float(fine_c[4] - a1 / (2 * a2)) if a2 < 0 and abs(a1 / (2 * a2)) <= step else float(fine_c[int(np.argmax(fine_s))])
    if kb not in imgs and n_mosaic:                                    # the best candidate is always in the mosaic
        cb = (centres[kb] + 0.5) / bin - 0.5
        imgs[kb] = recon.fbp_rows(sino[:, None, :], angles_deg, cb, filt, pad_factor, backend=backend)[0][lo:lo + crop, lo:lo + crop].astype(np.float32)
    order = sorted(imgs)
    return {"method": "sweep", "centres": centres, "scores": scores, "best": float(best), "best_candidate": float(centres[kb]),
            "mosaic_index": np.asarray(order), "mosaic": np.stack([imgs[k] for k in order]) if order else np.zeros((0, 1, 1), np.float32),
            "fine_centres": fine_c, "fine_scores": np.asarray(fine_s), "metric": metric, "bin": bin, "n_views": int(sino.shape[0]), "filter": filt, "pad_factor": pad_factor,
            "at_edge": bool(kb in (0, len(centres) - 1))}
