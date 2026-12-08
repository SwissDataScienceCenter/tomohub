"""Reconstruction worker: `python -m tomohub.worker <recon_dir>`. A separate process so that a crash, an out-of-memory kill or a preemption never takes the viewer
with it (ADR 0002). Reads recipe.json and scan.json (the Scan as it was when the job started), reconstructs in blocks of detector rows, writes volume.npy
block by block and records progress in status.json; a restart skips the blocks already done (the job is resumable). Cancel = a file named `cancel`."""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

import numpy as np

from . import display, recon
from .recipe import bin_rc, volume_shape
from .recons import read_json, write_json
from .scan import Scan


def blocks_for(recipe: dict, budget_gb: float):
    h, w = recipe["detector"]
    b = recipe["bin"]
    per_row = recipe["n_views"] * w * 4 * 2.5                       # counts + attenuation + one working copy, float32
    n = max(b, int(budget_gb * 1e9 // per_row) // b * b)
    r0, r1 = recipe["rows"]
    return [(a, min(a + n, r1)) for a in range(r0, r1, n)]


def run(rdir: str) -> int:
    recipe = read_json(os.path.join(rdir, "recipe.json"))
    spec = read_json(os.path.join(rdir, "scan.json"))
    spath, cancel = os.path.join(rdir, "status.json"), os.path.join(rdir, "cancel")
    st = read_json(spath, {})
    st.update(state="running", pid=os.getpid(), error=None)
    st.setdefault("created", time.time())
    t0 = time.time()
    prior = st.get("seconds") or 0.0
    backend = recipe["backend"]
    if backend == "auto":
        backend = "astra_torch" if recon.astra_available() else "numpy"
    st["backend"] = backend
    scan = Scan(spec)
    b = recipe["bin"]
    shape = volume_shape(recipe)
    st["total_rows"] = shape[0]
    vpath = os.path.join(rdir, "volume.npy")
    dtype = np.dtype(recipe["dtype"])
    vol = np.lib.format.open_memmap(vpath, mode="r+" if os.path.exists(vpath) else "w+", dtype=dtype, shape=shape)
    done = set(map(tuple, st.get("done_blocks", [])))
    views = np.asarray(recipe["views"])
    angles = scan.angles[views]
    centre_b = (recipe["centre"] + 0.5) / b - 0.5                  # the axis, in binned detector columns
    write_json(spath, st)
    try:
        for (a, z) in blocks_for(recipe, recipe["block_gb"]):
            if os.path.exists(cancel):
                st.update(state="cancelled", seconds=prior + time.time() - t0)
                write_json(spath, st)
                return 0
            if (a, z) in done:
                continue
            counts = scan.read_many(views, "counts", row_slice=slice(a, z))            # (V, rows, W); the Detector mask is filled per frame
            dark = bin_rc(scan.dark[a:z], b)
            flat = bin_rc(scan.flat("mean")[a:z], b)
            att = display.apply("attenuation", bin_rc(counts, b), dark, flat)
            del counts
            if recipe["destripe"]:
                att = recon.destripe(att, recipe["destripe"])
            out = recon.fbp_rows(att, angles, centre_b, recipe["filter"], recipe["pad_factor"], backend=backend)
            vol[(a - recipe["rows"][0]) // b:(z - recipe["rows"][0]) // b] = out.astype(dtype)
            vol.flush()
            done.add((a, z))
            st.update(done_blocks=sorted(done), done_rows=sum((zz - aa) // b for aa, zz in done), seconds=prior + time.time() - t0)
            write_json(spath, st)
        # a stable colour range for the viewer: percentiles of a sample of z slices, decimated
        zs = np.unique(np.linspace(0, shape[0] - 1, min(8, shape[0])).astype(int))
        sample = np.concatenate([np.asarray(vol[k, ::4, ::4], np.float32).ravel() for k in zs])
        lo, hi = np.percentile(sample, (1.0, 99.5))
        meta = {"shape": list(shape), "dtype": str(dtype), "range": [float(lo), float(hi)], "mean": float(sample.mean()), "std": float(sample.std()),
                "axes": "rows (detector rows, binned), y, x", "backend": backend}
        write_json(os.path.join(rdir, "meta.json"), meta)
        st.update(state="done", seconds=prior + time.time() - t0, finished=time.time())
        write_json(spath, st)
        try:
            from . import pyramid
            pyramid.build(rdir)                              # the viewer's levels; a failure here must not undo a finished reconstruction
            pyramid.build_x_cache(rdir)
        except Exception as e:
            write_json(os.path.join(rdir, "pyramid", "pyramid.json"), {"state": "failed", "error": f"{type(e).__name__}: {str(e)[:200]}"})
        return 0
    except Exception as e:
        st.update(state="failed", error=f"{type(e).__name__}: {str(e)[:300]}", seconds=prior + time.time() - t0)
        write_json(spath, st)
        traceback.print_exc()
        return 1


def run_pyramid(rdir: str) -> int:
    from . import pyramid
    try:
        pyramid.build(rdir)
        pyramid.build_x_cache(rdir)                          # after the viewer can already work from the pyramid
        return 0
    except Exception as e:
        os.makedirs(os.path.join(rdir, "pyramid"), exist_ok=True)
        write_json(os.path.join(rdir, "pyramid", "pyramid.json"), {"state": "failed", "error": f"{type(e).__name__}: {str(e)[:200]}"})
        traceback.print_exc()
        return 1


def run_xcache(rdir: str, min_voxels: int) -> int:
    """Only the local x-ordered copy of a finished Volume (a node that does not have it yet)."""
    from . import pyramid
    try:
        pyramid.build_x_cache(rdir, min_voxels)
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    if sys.argv[1] == "xcache":
        sys.exit(run_xcache(sys.argv[2], int(sys.argv[3])))
    sys.exit(run_pyramid(sys.argv[2]) if sys.argv[1] == "pyramid" else run(sys.argv[1]))
