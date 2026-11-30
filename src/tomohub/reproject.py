"""Re-projection and the projection error (M4).

A finished Reconstruction is forward-projected at the angles of the Projections and compared, in attenuation, with the measured ones. The result lives next to the
Reconstruction: <recon>/reproj/{status.json, stats.json, fit.npy, residual.npy, worker.log, cancel}.

  * residual.npy  float16 (V, R, C): measured attenuation minus re-projection, for EVERY projection of the Scan (the ones the Recipe left out too), at the
                  Reconstruction's row range and binning. "Measured" is what the reconstruction saw: Detector mask filled, binned, destriped when the Recipe destriped.
  * fit.npy       float16 (V, R, C): the re-projection itself (measured = fit + residual); optional (`store_fit`).
  * stats.json    per-projection / per-row / per-column residual RMS and mean, the least-squares gain between re-projection and measurement, overall figures.

This is NOT a held-out test: the reconstruction was fitted to these projections, so a small residual says the volume explains the data, not that it is right (a noise-fitting
reconstruction scores best). The projections the Recipe did not use are the exception, and are reported separately. For a 360 degree scan the residual also tests the Rotation
centre (a wrong axis makes opposite views disagree); for a 180 degree scan a shifted volume re-projects almost as well as the right one, so the test is weak there.
"""
from __future__ import annotations

import os
import sys
import time
import traceback

import numpy as np

from . import display, recon
from .errors import TomoHubError
from .recipe import bin_rc
from .recons import read_json, write_json
from .scan import Scan

CAVEAT = ("not a held-out metric: the reconstruction was fitted to these projections. A small residual means the volume explains the data, not that the volume is right; "
          "only projections the Recipe did not use are held out. For a 180 degree scan the Rotation-centre test is weak (a shifted volume re-projects almost as well).")
CPU_SECONDS_PER_VOXEL_VIEW = 4e-9                 # numpy reference, 16 threads (measured in tests/M4)


def reproj_dir(rdir: str) -> str:
    return os.path.join(rdir, "reproj")


def add_centred(st: dict) -> dict:
    """The residual with each projection's own mean removed. A constant offset per projection (a flat field that does not match the exposure, background) cannot be produced
    by a filtered back-projection of the volume (the ramp filter kills it), so it dominates the plain RMS on real data; the centred figures say what is left once it is set aside.
    Derived from the stored per-projection RMS and mean, so results written before this existed get it too."""
    pv = st["per_view"]
    if "rms_centred" not in pv:
        pv["rms_centred"] = [round(float(np.sqrt(max(r * r - m * m, 0.0))), 6) for r, m in zip(pv["rms"], pv["mean"])]
    used = np.asarray(pv["used"], bool)
    rc, mr, ms = np.asarray(pv["rms_centred"]), np.asarray(pv["measured_rms"]), np.asarray(pv["mean"])
    for key, mask in (("overall", np.ones_like(used)), ("used", used), ("not_used", ~used)):
        b = st.get(key)
        if b and "rms_centred" not in b and mask.any():
            b["rms_centred"] = float(np.sqrt((rc[mask] ** 2).mean()))
            b["relative_rms_centred"] = float(np.sqrt((rc[mask] ** 2).sum() / max((mr[mask] ** 2).sum(), 1e-30)))
    return st


def read_stats(rdir: str):
    st = read_json(os.path.join(reproj_dir(rdir), "stats.json"))
    return add_centred(st) if st else st


def read_status(rdir: str) -> dict:
    return read_json(os.path.join(reproj_dir(rdir), "status.json"), {"state": "none"})


def open_arrays(rdir: str):
    """(residual, fit or None) as read-only memory maps (V, R, C), or None when there is no finished re-projection."""
    d = reproj_dir(rdir)
    p = os.path.join(d, "residual.npy")
    if not os.path.exists(p):
        return None
    q = os.path.join(d, "fit.npy")
    return np.load(p, mmap_mode="r"), (np.load(q, mmap_mode="r") if os.path.exists(q) else None)


def plan(recipe: dict, n_projections: int, params: dict) -> dict:
    """What the job will do and cost: the projections, the output shapes and sizes."""
    b = recipe["bin"]
    rows = (recipe["rows"][1] - recipe["rows"][0]) // b
    cols = recipe["detector"][1] // b
    views = list(range(n_projections)) if params.get("views", "all") == "all" else list(recipe["views"])
    item = 2
    out = {"views": len(views), "shape": [len(views), rows, cols], "residual_gb": round(len(views) * rows * cols * item / 1e9, 3),
           "fit_gb": round(len(views) * rows * cols * item / 1e9, 3) if params.get("store_fit", True) else 0.0,
           "projections_read_gb": round(len(views) * recipe["detector"][0] * recipe["detector"][1] * 2 / 1e9, 2)}
    out["cpu_seconds"] = int(rows * cols * cols * len(views) * CPU_SECONDS_PER_VOXEL_VIEW)
    return out


def blocks(recipe: dict, n_views: int, budget_gb: float):
    b = recipe["bin"]
    w = recipe["detector"][1]
    per_row = n_views * w * 4 * 4.0                    # counts + attenuation + re-projection + residual, float32
    n = max(b, int(budget_gb * 1e9 // per_row) // b * b)
    r0, r1 = recipe["rows"]
    return [(a, min(a + n, r1)) for a in range(r0, r1, n)]


def run(rdir: str) -> int:
    d = reproj_dir(rdir)
    job = read_json(os.path.join(d, "job.json"))
    recipe = read_json(os.path.join(rdir, "recipe.json"))
    spec = read_json(os.path.join(rdir, "scan.json"))
    spath, cancel = os.path.join(d, "status.json"), os.path.join(d, "cancel")
    st = read_json(spath, {})
    st.update(state="running", pid=os.getpid(), error=None)
    st.setdefault("created", time.time())
    t0, prior = time.time(), st.get("seconds") or 0.0
    backend = job["backend"]
    if backend == "auto":
        backend = "astra_torch" if recon.astra_available() else "numpy"
    st["backend"] = backend
    write_json(spath, st)
    try:
        scan = Scan(spec)
        b = recipe["bin"]
        views = np.asarray(job["views"], int)
        used = np.isin(views, np.asarray(recipe["views"], int))
        angles = scan.angles[views]
        nb_rows = (recipe["rows"][1] - recipe["rows"][0]) // b
        cols = recipe["detector"][1] // b
        centre_b = (recipe["centre"] + 0.5) / b - 0.5
        vol = np.load(os.path.join(rdir, "volume.npy"), mmap_mode="r")
        shape = (len(views), nb_rows, cols)

        def memmap(name):
            p = os.path.join(d, name)
            return np.lib.format.open_memmap(p, mode="r+" if os.path.exists(p) else "w+", dtype=np.float16, shape=shape)
        res_mm = memmap("residual.npy")
        fit_mm = memmap("fit.npy") if job["store_fit"] else None
        acc = read_json(os.path.join(d, "acc.json")) if st.get("done_blocks") else None
        if acc is None:
            acc = {"v_sum": [0.0] * len(views), "v_sq": [0.0] * len(views), "v_msq": [0.0] * len(views), "v_xy": [0.0] * len(views), "v_xx": [0.0] * len(views),
                   "n_per_view": 0, "row_sq": [0.0] * nb_rows, "row_sum": [0.0] * nb_rows, "col_sq": [0.0] * cols, "col_msq": [0.0] * cols}
        done = set(map(tuple, st.get("done_blocks", [])))
        st["total_rows"] = nb_rows
        for (a, z) in blocks(recipe, len(views), job["block_gb"]):
            if os.path.exists(cancel):
                st.update(state="cancelled", seconds=prior + time.time() - t0)
                write_json(spath, st)
                return 0
            if (a, z) in done:
                continue
            counts = scan.read_many(views, "counts", row_slice=slice(a, z))
            dark, flat = bin_rc(scan.dark[a:z], b), bin_rc(scan.flat("mean")[a:z], b)
            meas = display.apply("attenuation", bin_rc(counts, b), dark, flat)
            del counts
            if recipe["destripe"]:
                meas = recon.destripe(meas, recipe["destripe"])
            ia, iz = (a - recipe["rows"][0]) // b, (z - recipe["rows"][0]) // b
            fit = recon.forward_rows(np.asarray(vol[ia:iz], np.float32), angles, centre_b, cols, backend)
            res = meas - fit
            res_mm[:, ia:iz] = res.astype(np.float16)
            if fit_mm is not None:
                fit_mm[:, ia:iz] = fit.astype(np.float16)
            acc["v_sum"] = (np.asarray(acc["v_sum"]) + res.sum(axis=(1, 2))).tolist()
            acc["v_sq"] = (np.asarray(acc["v_sq"]) + (res.astype(np.float64) ** 2).sum(axis=(1, 2))).tolist()
            acc["v_msq"] = (np.asarray(acc["v_msq"]) + (meas.astype(np.float64) ** 2).sum(axis=(1, 2))).tolist()
            acc["v_xy"] = (np.asarray(acc["v_xy"]) + (fit.astype(np.float64) * meas).sum(axis=(1, 2))).tolist()
            acc["v_xx"] = (np.asarray(acc["v_xx"]) + (fit.astype(np.float64) ** 2).sum(axis=(1, 2))).tolist()
            acc["n_per_view"] += (iz - ia) * cols
            acc["row_sq"][ia:iz] = (res.astype(np.float64) ** 2).sum(axis=(0, 2)).tolist()
            acc["row_sum"][ia:iz] = res.sum(axis=(0, 2)).tolist()
            acc["col_sq"] = (np.asarray(acc["col_sq"]) + (res.astype(np.float64) ** 2).sum(axis=(0, 1))).tolist()
            acc["col_msq"] = (np.asarray(acc["col_msq"]) + (meas.astype(np.float64) ** 2).sum(axis=(0, 1))).tolist()
            del meas, fit, res
            res_mm.flush()
            if fit_mm is not None:
                fit_mm.flush()
            done.add((a, z))
            write_json(os.path.join(d, "acc.json"), acc)
            st.update(done_blocks=sorted(done), done_rows=sum((zz - aa) // b for aa, zz in done), seconds=prior + time.time() - t0)
            write_json(spath, st)
        stats = add_centred(summarise(acc, views, used, angles, nb_rows, cols, recipe, backend))
        write_json(os.path.join(d, "stats.json"), stats)
        o = stats["overall"]
        st.update(state="done", seconds=prior + time.time() - t0, finished=time.time(),
                  summary={"rms": o["rms"], "relative_rms": o["relative_rms"], "rms_centred": o["rms_centred"], "offset": o["mean"], "gain": o["gain"], "rms_used": (stats["used"] or {}).get("rms"),
                           "rms_not_used": (stats["not_used"] or {}).get("rms")})
        write_json(spath, st)
        return 0
    except Exception as e:
        st.update(state="failed", error=f"{type(e).__name__}: {str(e)[:300]}", seconds=prior + time.time() - t0)
        write_json(spath, st)
        traceback.print_exc()
        return 1


def summarise(acc: dict, views, used, angles, nb_rows: int, cols: int, recipe: dict, backend: str) -> dict:
    n = acc["n_per_view"]
    v_sq, v_sum, v_msq = np.asarray(acc["v_sq"]), np.asarray(acc["v_sum"]), np.asarray(acc["v_msq"])
    xy, xx = np.asarray(acc["v_xy"]), np.asarray(acc["v_xx"])
    rms, mean, meas_rms = np.sqrt(v_sq / n), v_sum / n, np.sqrt(v_msq / n)
    gain = np.divide(xy, xx, out=np.ones_like(xy), where=xx > 0)
    nv = len(views)

    def block(mask):
        if not mask.any():
            return None
        k = int(mask.sum())
        return {"views": k, "rms": float(np.sqrt(v_sq[mask].sum() / (n * k))), "mean": float(v_sum[mask].sum() / (n * k)),
                "relative_rms": float(np.sqrt(v_sq[mask].sum() / max(v_msq[mask].sum(), 1e-30))), "gain": float(xy[mask].sum() / max(xx[mask].sum(), 1e-30))}
    every = np.ones(nv, bool)
    return {"recon_centre": recipe["centre"], "backend": backend, "caveat": CAVEAT, "n_views": nv, "shape": [nv, nb_rows, cols],
            "overall": block(every), "used": block(used), "not_used": block(~used),
            "per_view": {"index": [int(i) for i in views], "angle": [round(float(a), 4) for a in angles], "used": [bool(u) for u in used], "rms": [round(float(x), 6) for x in rms],
                         "mean": [round(float(x), 6) for x in mean], "measured_rms": [round(float(x), 6) for x in meas_rms], "gain": [round(float(x), 5) for x in gain]},
            "per_row": {"rms": [round(float(x), 6) for x in np.sqrt(np.asarray(acc["row_sq"]) / (nv * cols))], "mean": [round(float(x), 6) for x in np.asarray(acc["row_sum"]) / (nv * cols)]},
            "per_column": {"rms": [round(float(x), 6) for x in np.sqrt(np.asarray(acc["col_sq"]) / (nv * nb_rows))],
                           "measured_rms": [round(float(x), 6) for x in np.sqrt(np.asarray(acc["col_msq"]) / (nv * nb_rows))]}}


def start_info(recipe: dict, n_projections: int, params: dict) -> dict:
    if params.get("views", "all") not in ("all", "used"):
        raise TomoHubError("invalid_value", f"views {params.get('views')!r}", "views", "use 'all' (every projection, the unused ones are held out) or 'used'")
    return plan(recipe, n_projections, params)


if __name__ == "__main__":
    sys.exit(run(sys.argv[1]))
