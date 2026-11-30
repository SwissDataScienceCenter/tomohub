"""Detector mask: hot pixels and unreliable regions in detector coordinates, supplied by a person or the agent.

spec = {"pixels": [[row, col], ...], "regions": [[row0, row1, col0, col1], ...]}   (regions half-open, like slices)
Masked pixels are filled with the median of the good pixels in a (2r+1)^2 window before the attenuation is computed.
`hot_pixel_candidates` only proposes; nothing is masked without being written into the spec.
"""
import numpy as np

from .errors import TomoHubError


def build(spec, shape) -> np.ndarray:
    """Boolean (H, W) mask, True = unreliable."""
    h, w = shape
    m = np.zeros(shape, bool)
    for j, (r, c) in enumerate((spec or {}).get("pixels", [])):
        if not (0 <= r < h and 0 <= c < w):
            raise TomoHubError("pixel_out_of_range", f"pixel ({r}, {c}) outside the {h}x{w} detector", f"detector_mask.pixels[{j}]", f"rows 0..{h - 1}, columns 0..{w - 1}")
        m[r, c] = True
    for j, (r0, r1, c0, c1) in enumerate((spec or {}).get("regions", [])):
        if not (0 <= r0 < r1 <= h and 0 <= c0 < c1 <= w):
            raise TomoHubError("region_out_of_range", f"region {[r0, r1, c0, c1]} outside the {h}x{w} detector", f"detector_mask.regions[{j}]", "regions are [row0, row1, col0, col1], half-open, inside the detector")
        m[r0:r1, c0:c1] = True
    return m


def fill(img: np.ndarray, mask: np.ndarray, radius: int = 2) -> np.ndarray:
    """Median-fill the masked pixels from their good neighbours; a pixel with no good neighbour in the window grows the window."""
    if not mask.any():
        return img
    out = img.astype(np.float32, copy=True)
    h, w = img.shape
    for r, c in zip(*np.nonzero(mask)):
        rad = radius
        while True:
            r0, r1, c0, c1 = max(0, r - rad), min(h, r + rad + 1), max(0, c - rad), min(w, c + rad + 1)
            good = ~mask[r0:r1, c0:c1]
            if good.any() or (r0 == 0 and c0 == 0 and r1 == h and c1 == w):
                out[r, c] = np.median(img[r0:r1, c0:c1][good]) if good.any() else np.median(img)
                break
            rad *= 2
    return out


def hot_pixel_candidates(stack_median: np.ndarray, k: float = 6.0, size: int = 5, limit: int = 200) -> dict:
    """Propose hot or dead pixels from an image that is stable over projections (their per-pixel median): pixels that differ from the
    local spatial median by more than k robust sigmas. Returns {"pixels": [[r, c], ...], "n_found": N, "robust_sigma": s}."""
    from scipy.ndimage import median_filter
    local = median_filter(stack_median.astype(np.float32), size=size, mode="nearest")
    d = stack_median - local
    sigma = 1.4826 * np.median(np.abs(d - np.median(d))) + 1e-12
    hits = np.argwhere(np.abs(d) > k * sigma)
    order = np.argsort(-np.abs(d[tuple(hits.T)]))
    hits = hits[order]
    return {"pixels": hits[:limit].tolist(), "n_found": int(len(hits)), "robust_sigma": float(sigma)}
