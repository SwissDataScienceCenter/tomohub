"""Import an existing volume into a Workspace, as a Volume of kind `imported` (Reconstruction-only work: the algorithm's input is a reconstruction, there may be no projections).

    python -m tomohub.importvol <dir>     reads <dir>/recipe.json {kind: imported, source: PATH, dataset, link}, writes volume.npy (float32, (rows, y, x)), meta.json, status.json and the pyramid

Formats: .npy (3D), .h5/.hdf5 (a 3D dataset; `dataset` names it), a multi-page .tif/.tiff, or a folder of single-slice TIFFs (sorted naturally). Axis 0 is the "row" axis (the
axial z of a reconstruction); the Slice viewer's z plane is the usual axial image. Like a Reconstruction it is a memory-mapped npy afterwards, so everything that reads a volume
(viewer, ortho, 3D, Fourier, spectrum, comparisons, movies) works on it. `link: true` symlinks a float32 C-order .npy instead of copying it (no disk, but the source must stay)."""
from __future__ import annotations

import glob
import os
import re
import sys
import time
import traceback

import numpy as np

from .errors import TomoHubError
from .recons import read_json, write_json

CHUNK_BYTES = 256 * 2**20


def _natural(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


class _TiffStack:
    """slices of a TIFF file (pages) or of a folder of TIFFs, indexed like an array along axis 0."""

    def __init__(self, path: str):
        import tifffile
        self._tf, self.path = tifffile, path
        if os.path.isdir(path):
            self.files = sorted([f for e in ("*.tif", "*.tiff") for f in glob.glob(os.path.join(path, e))], key=_natural)
            if not self.files:
                raise TomoHubError("no_files", f"no .tif/.tiff files in {path}", "path", "check the folder")
            first = tifffile.imread(self.files[0])
            if first.ndim != 2:
                raise TomoHubError("bad_volume", f"the TIFFs in {path} are {first.ndim}D, expected one 2D slice per file", "path", "give a folder of 2D slices or one multi-page TIFF")
            self.shape, self.dtype = (len(self.files),) + first.shape, first.dtype
        else:
            with tifffile.TiffFile(path) as t:
                self.shape, self.dtype = tuple(t.series[0].shape), t.series[0].dtype
            self.files = None

    def __getitem__(self, sl: slice) -> np.ndarray:
        a, b, _ = sl.indices(self.shape[0])
        if self.files is not None:
            return np.stack([self._tf.imread(f) for f in self.files[a:b]])
        return np.asarray(self._tf.imread(self.path, key=slice(a, b))).reshape((b - a,) + self.shape[1:])


def open_source(path: str, dataset: str | None = None):
    """(array-like with .shape/.dtype and slicing along axis 0, closer). Raises TomoHubError when the file is not a 3D volume."""
    low = path.lower()
    if os.path.isdir(path) or low.endswith((".tif", ".tiff")):
        a, close = _TiffStack(path), (lambda: None)
    elif low.endswith(".npy"):
        a, close = np.load(path, mmap_mode="r"), (lambda: None)
    elif low.endswith((".h5", ".hdf5")):
        import h5py
        f = h5py.File(path, "r")
        if dataset is None:
            names = []
            f.visititems(lambda n, o: names.append(n) if isinstance(o, h5py.Dataset) and o.ndim == 3 else None)
            f.close()
            raise TomoHubError("no_dataset", f"{path} needs `dataset`: the name of the 3D dataset", "dataset", f"3D datasets: {names[:20]}")
        if dataset not in f:
            names = list(f.keys())
            f.close()
            raise TomoHubError("no_dataset", f"{dataset!r} not in {path}", "dataset", f"top-level names: {names[:20]}")
        a, close = f[dataset], f.close
    else:
        raise TomoHubError("bad_format", f"cannot import {path}", "path", "use a .npy, .h5/.hdf5 (with dataset), a multi-page .tif/.tiff or a folder of TIFF slices")
    if len(a.shape) != 3:
        close()
        raise TomoHubError("bad_volume", f"{path} is {len(a.shape)}D {list(a.shape)}, a volume must be 3D (rows/z, y, x)", "path", "for a 4D or 2D array, save the 3D part you want as its own file")
    if not np.issubdtype(np.dtype(a.dtype), np.number) and np.dtype(a.dtype) != bool:
        close()
        raise TomoHubError("bad_volume", f"dtype {a.dtype} is not numeric", "path", "convert to float32 or an integer type first")
    return a, close


def inspect(path: str, dataset: str | None = None) -> dict:
    a, close = open_source(path, dataset)
    try:
        return {"shape": [int(s) for s in a.shape], "dtype": str(np.dtype(a.dtype)), "size_gb": round(int(np.prod(a.shape)) * 4 / 1e9, 2)}
    finally:
        close()


def _meta(vol: np.ndarray, src: dict) -> dict:
    zs = np.unique(np.linspace(0, vol.shape[0] - 1, min(8, vol.shape[0])).astype(int))
    sample = np.concatenate([np.asarray(vol[k, ::4, ::4], np.float32).ravel() for k in zs])
    sample = sample[np.isfinite(sample)]
    lo, hi = np.percentile(sample, (1.0, 99.5)) if sample.size else (0.0, 1.0)
    return {"shape": [int(s) for s in vol.shape], "dtype": str(vol.dtype), "range": [float(lo), float(hi)], "mean": float(sample.mean()) if sample.size else 0.0,
            "std": float(sample.std()) if sample.size else 0.0, "axes": "rows (z), y, x", "backend": "import", "imported": src}


def run(rdir: str) -> int:
    rec = read_json(os.path.join(rdir, "recipe.json"))
    spath, cancel = os.path.join(rdir, "status.json"), os.path.join(rdir, "cancel")
    st = read_json(spath, {})
    st.update(state="running", pid=os.getpid(), error=None)
    st.setdefault("created", time.time())
    write_json(spath, st)
    t0, close = time.time(), (lambda: None)
    try:
        src, close = open_source(rec["source"], rec.get("dataset"))
        shape = tuple(int(s) for s in src.shape)
        st.update(total_rows=shape[0], done_rows=0, backend="import")
        write_json(spath, st)
        vpath = os.path.join(rdir, "volume.npy")
        linkable = rec.get("link") and rec["source"].lower().endswith(".npy") and isinstance(src, np.ndarray) and src.dtype == np.float32 and src.flags["C_CONTIGUOUS"]
        if rec.get("link") and not linkable:
            raise TomoHubError("cannot_link", "link needs a C-ordered float32 .npy", "link", "import without link (it is copied and converted to float32)")
        if linkable:
            if os.path.lexists(vpath):
                os.remove(vpath)
            os.symlink(os.path.abspath(rec["source"]), vpath)
            vol = np.load(vpath, mmap_mode="r")
        else:
            vol = np.lib.format.open_memmap(vpath, mode="w+", dtype=np.float32, shape=shape)
            step = max(1, CHUNK_BYTES // (shape[1] * shape[2] * 4))
            for a in range(0, shape[0], step):
                if os.path.exists(cancel):
                    st.update(state="cancelled", seconds=time.time() - t0)
                    write_json(spath, st)
                    return 0
                vol[a:a + step] = np.asarray(src[a:a + step], np.float32)
                st.update(done_rows=min(a + step, shape[0]), seconds=time.time() - t0)
                write_json(spath, st)
            vol.flush()
        meta = _meta(vol, {"path": rec["source"], "dataset": rec.get("dataset"), "dtype": str(np.dtype(src.dtype)), "link": bool(linkable)})
        write_json(os.path.join(rdir, "meta.json"), meta)
        st.update(state="done", done_rows=shape[0], seconds=time.time() - t0, finished=time.time())
        write_json(spath, st)
        try:
            from . import pyramid
            pyramid.build(rdir)
            pyramid.build_x_cache(rdir)
        except Exception as e:                     # a pyramid failure must not undo a finished import
            os.makedirs(os.path.join(rdir, "pyramid"), exist_ok=True)
            write_json(os.path.join(rdir, "pyramid", "pyramid.json"), {"state": "failed", "error": f"{type(e).__name__}: {str(e)[:200]}"})
        return 0
    except Exception as e:
        st.update(state="failed", error=f"{type(e).__name__}: {str(e)[:300]}", seconds=time.time() - t0)
        write_json(spath, st)
        traceback.print_exc()
        return 1
    finally:
        close()


if __name__ == "__main__":
    sys.exit(run(sys.argv[1]))
