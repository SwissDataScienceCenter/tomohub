"""The Recipe: the complete, saved list of choices that turns a Scan into a Reconstruction (CONTEXT.md). Validated here, resolved against the Scan when a job
starts (the resolved copy, with the Rotation centre actually used and the explicit list of projections, is what is stored as provenance)."""
from __future__ import annotations

import hashlib

import numpy as np

from . import recon
from .errors import TomoHubError
from .scene import Bool, Choice, Free, Int, Num, clean_params

RECIPE_SPECS = {
    "algorithm": Choice(["fbp"], doc="filtered back-projection (parallel beam); iterative algorithms come later"),
    "filter": Choice(list(recon.FILTERS), "ram-lak", "ramp filter window; Ram-Lak is the project default"),
    "pad_factor": Num(2.0, 1.0, 3.0, "sinogram padding, the interior-tomography halo fix; 2.0 is the project standard"),
    "destripe": Int(0, 201, 31, "ring suppression: kernel (columns) of the view-average trend; 0 = off"),
    "rows": Free(None, "[first, stop) detector rows to reconstruct; null = all"),
    "bin": Int(1, 16, 1, "average this many neighbouring detector rows and columns (of the counts) before reconstructing"),
    "centre": Num(None, 0, None, "Rotation centre (detector column); null = the Scan's committed one"),
    "dtype": Choice(["float32", "float16"], doc="stored voxel type"),
    "backend": Choice(["auto", "numpy", "astra_torch"], doc="auto = the GPU when present, else the numpy reference (slow: tests and small scans)"),
    "block_gb": Num(4.0, 1e-6, 64.0, "memory budget for one block of projection rows"),
}

CPU_SECONDS_PER_PIXEL_VIEW = 8.3e-9       # numpy reference, measured with 16 threads (M2)
CPU_REFUSE_SECONDS = 600


def bin_rc(a: np.ndarray, b: int) -> np.ndarray:
    """Average b x b neighbours of the last two axes (the remainder at the edges is dropped)."""
    if b <= 1:
        return a
    r, c = (a.shape[-2] // b) * b, (a.shape[-1] // b) * b
    return a[..., :r, :c].reshape(*a.shape[:-2], r // b, b, c // b, b).mean(axis=(-3, -1))


def clean(given: dict) -> dict:
    return clean_params(RECIPE_SPECS, given or {}, "recipe")


def resolve(scan, given: dict) -> dict:
    """The Recipe with every default and every dependence on the Scan filled in. Raises structured errors for what cannot be reconstructed."""
    r = clean(given)
    if scan.angles is None:
        raise TomoHubError("no_angles", "a reconstruction needs the scan's angles", "angles", "give them with scan_edit")
    if (scan.spec.get("geometry") or {}).get("kind", "parallel") != "parallel":
        raise TomoHubError("not_supported", "only parallel-beam CT is reconstructed so far; laminography comes later", "geometry", "use a CT scan")
    h, w = scan.shape
    b = r["bin"]
    committed = (scan.spec.get("rotation_centre") or {}).get("column")
    centre = r["centre"] if r["centre"] is not None else committed
    if centre is None:
        raise TomoHubError("no_rotation_centre", "no Rotation centre: the Recipe gives none and the Scan has none committed", "centre",
                           'estimate it (analyze rotation_centre) and commit with scan_edit({"rotation_centre": {"column": ...}}), or put "centre" in the Recipe')
    if not 0 <= centre <= w - 1:
        raise TomoHubError("out_of_range", f"centre {centre} is outside the detector 0..{w - 1}", "centre", f"use 0..{w - 1}")
    rows = r["rows"] if r["rows"] is not None else [0, h]
    if not (isinstance(rows, (list, tuple)) and len(rows) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in rows) and 0 <= rows[0] < rows[1] <= h):
        raise TomoHubError("invalid_value", f"rows {rows!r} must be [first, stop) with 0 <= first < stop <= {h}", "rows", f"e.g. [100, 164] of {h}")
    r0 = rows[0] // b * b
    r1 = rows[1] // b * b
    if r1 <= r0:
        raise TomoHubError("invalid_value", f"rows {rows} hold no complete bin of {b} rows", "rows", "widen the range or lower the bin")
    sel = scan.selected()
    if len(sel) < 8:
        raise TomoHubError("too_few_projections", f"{len(sel)} projections selected", "selection", "a reconstruction needs many views")
    out = dict(r)
    out.update({"rows": [int(r0), int(r1)], "centre": float(centre), "centre_source": "recipe" if r["centre"] is not None else "scan.rotation_centre",
                "views": [int(i) for i in sel], "n_views": int(len(sel)), "angle_range_deg": [float(scan.angles[sel[0]]), float(scan.angles[sel[-1]])],
                "detector": [int(h), int(w)], "mode": "attenuation", "flat": "mean"})
    return out


def volume_shape(recipe: dict) -> tuple:
    b = recipe["bin"]
    c = recipe["detector"][1] // b
    return ((recipe["rows"][1] - recipe["rows"][0]) // b, c, c)


def estimate(recipe: dict, backend: str) -> dict:
    """What the job will cost, stated before it starts."""
    shape = volume_shape(recipe)
    n_rec = int(round(shape[1] * recipe["pad_factor"])) if recipe["pad_factor"] > 1 else shape[1]
    item = 2 if recipe["dtype"] == "float16" else 4
    est = {"volume_shape": list(shape), "volume_gb": round(float(np.prod(shape)) * item / 1e9, 3), "views": recipe["n_views"], "backend": backend,
           "projection_gb_read": round(recipe["n_views"] * recipe["detector"][0] * recipe["detector"][1] * 2 / 1e9, 2)}
    if backend == "numpy":
        est["cpu_seconds"] = int(shape[0] * n_rec ** 2 * recipe["n_views"] * CPU_SECONDS_PER_PIXEL_VIEW)
    return est


def recipe_hash(recipe: dict) -> str:
    keep = {k: v for k, v in recipe.items() if k not in ("block_gb", "backend")}
    return hashlib.sha1(repr(sorted(keep.items())).encode()).hexdigest()[:10]
