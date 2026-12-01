"""Reconstructions on disk, inside a Workspace:  <workspace>/recons/<id>/{recipe.json, scan.json, status.json, meta.json, volume.npy, worker.log, cancel}.
Ids are r1, r2, ... and are never reused. status.json is written by the worker (atomically); everything here only reads it, so a restarted viewer finds
every Reconstruction and any job that was interrupted."""
from __future__ import annotations

import json
import os
import re
import time

import numpy as np


def recons_root(ws_root: str) -> str:
    return os.path.join(ws_root, "recons")


def recon_dir(ws_root: str, rid: str) -> str:
    return os.path.join(recons_root(ws_root), rid)


def new_id(ws_root: str, prefix: str = "r") -> str:
    """r1, r2, ... for Reconstructions, f1, f2, ... for Fourier volumes; never reused."""
    os.makedirs(recons_root(ws_root), exist_ok=True)
    n = max([int(m.group(1)) for d in os.listdir(recons_root(ws_root)) if (m := re.fullmatch(prefix + r"(\d+)", d))] or [0])
    rid = f"{prefix}{n + 1}"
    os.makedirs(recon_dir(ws_root, rid))
    return rid


def write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def read_json(path: str, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def read_status(ws_root: str, rid: str) -> dict:
    return read_json(os.path.join(recon_dir(ws_root, rid), "status.json"), {"state": "unknown"})


def list_recons(ws_root: str) -> list[dict]:
    out = []
    root = recons_root(ws_root)
    for d in sorted(os.listdir(root), key=lambda s: (s[0], int(s[1:]) if s[1:].isdigit() else 0)) if os.path.isdir(root) else []:
        rd = os.path.join(root, d)
        recipe, st, meta = read_json(os.path.join(rd, "recipe.json")), read_status(ws_root, d), read_json(os.path.join(rd, "meta.json"), {})
        if recipe is None:
            continue
        out.append({"id": d, "kind": recipe.get("kind", "reconstruct"), "source": recipe.get("source"), "window": recipe.get("window"), "state": st.get("state"), "done_rows": st.get("done_rows"), "total_rows": st.get("total_rows"), "backend": st.get("backend"),
                    "seconds": st.get("seconds"), "shape": meta.get("shape") or None, "dtype": recipe.get("dtype"), "centre": recipe.get("centre"),
                    "filter": recipe.get("filter"), "pad_factor": recipe.get("pad_factor"), "rows": recipe.get("rows"), "bin": recipe.get("bin"), "n_views": recipe.get("n_views"),
                    "created": st.get("created"), "error": st.get("error")})
    return out


def finished(ws_root: str) -> list[dict]:
    """The finished Reconstructions and imported volumes (not the Fourier volumes): what "the newest" means when a panel names none."""
    return [r for r in list_recons(ws_root) if r["state"] == "done" and r["kind"] in ("reconstruct", "imported")]


def open_volume(ws_root: str, rid: str):
    """The volume as a read-only memory map (rows, y, x), or None while the job has not created it."""
    p = os.path.join(recon_dir(ws_root, rid), "volume.npy")
    return np.load(p, mmap_mode="r") if os.path.exists(p) else None


def now() -> float:
    return time.time()
