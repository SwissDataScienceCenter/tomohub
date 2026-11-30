"""File access: everything TomoHub reads must lie under an allowed root; it writes only under the Workspace and data roots."""
from __future__ import annotations

import glob
import os
import re
from pathlib import Path

import h5py
import numpy as np

from .errors import TomoHubError


def natural_key(p):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(p))]


class PathGuard:
    def __init__(self, read_roots, write_roots=()):
        self.read_roots = [Path(r).resolve() for r in read_roots]
        self.write_roots = [Path(r).resolve() for r in write_roots]

    def _under(self, p: Path, roots) -> bool:
        return any(p == r or r in p.parents for r in roots)

    def check(self, path, must_exist=True, write=False) -> Path:
        p = Path(path).expanduser()
        if not p.is_absolute():
            raise TomoHubError("relative_path", f"{str(path)!r} is not an absolute path", str(path), "give an absolute path")
        p = p.resolve()
        roots = self.write_roots if write else self.read_roots + self.write_roots
        if not self._under(p, roots):
            raise TomoHubError("path_not_allowed", f"{p} is outside the allowed {'write' if write else 'read'} roots", str(path),
                               f"allowed: {[str(r) for r in roots]}")
        if must_exist and not p.exists():
            raise TomoHubError("not_found", f"{p} does not exist", str(path), "check the path with list_data")
        return p

    def describe_file(self, p: Path) -> dict:
        info = {"name": p.name, "path": str(p), "size_mb": round(p.stat().st_size / 1e6, 2)}
        try:
            if p.suffix == ".npy":
                a = np.load(p, mmap_mode="r")
                info.update(kind="npy", shape=list(a.shape), dtype=str(a.dtype), role="mask (True = show)" if a.dtype == bool else f"{a.ndim}D array")
            elif p.suffix == ".npz":
                with np.load(p) as z:
                    info.update(kind="npz", arrays={k: list(z[k].shape) for k in z.files})
            elif p.suffix in (".h5", ".hdf5"):
                with h5py.File(p, "r") as f:
                    out = {}
                    f.visititems(lambda n, o: out.__setitem__(n, [list(o.shape), str(o.dtype)]) if isinstance(o, h5py.Dataset) and len(out) < 40 else None)
                    info.update(kind="hdf5", datasets=out)
            elif p.suffix == ".json" and p.name == "scan.json":
                info.update(kind="scan.json")
        except Exception as e:
            info.update(kind="unreadable", error=str(e)[:120])
        return info

    def list(self, path, limit=60) -> dict:
        p = self.check(path)
        if p.is_file():
            return {"path": str(p), "kind": "file", "file": self.describe_file(p)}
        entries = sorted(p.iterdir(), key=natural_key)
        tifs = [e for e in entries if e.suffix.lower() in (".tif", ".tiff")]
        files = [e for e in entries if e.is_file() and e.suffix in (".h5", ".hdf5", ".npy", ".npz")]
        out = {"path": str(p), "kind": "directory", "directories": [e.name for e in entries if e.is_dir()][:limit],
               "files": [self.describe_file(f) for f in files[:limit]], "truncated": len(files) > limit}
        if tifs:
            out["tiff_frames"] = {"count": len(tifs), "first": tifs[0].name, "last": tifs[-1].name,
                                  "logs": [e.name for e in entries if e.suffix == ".log"],
                                  "hint": "a TIFF folder: use open_scan(workspace, path) to propose a scan.json from the log"}
        return out
