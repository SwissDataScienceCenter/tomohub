"""Multi-resolution pyramid of a Volume, for the Slice viewer. Level 0 is the Volume itself (volume.npy); every further level halves ALL three axes by averaging
(the last voxel of an odd axis is repeated), down to a level whose largest axis is at most TILE (so the coarsest level is one tile per plane). Isotropic halving keeps
the tile geometry trivial: a level-k pixel is 2^k voxels wide in every direction. Levels are float32 `pyramid/L<k>.npy` next to the volume; `pyramid.json` says
which exist and holds the 16-bit quantisation range the tiles are sent in (the browser dequantises, so a colour-range change needs no request).

Built by a worker process (`python -m tomohub.worker pyramid <dir>`, or at the end of a reconstruction job), streaming along z so memory stays small."""
from __future__ import annotations

import glob
import hashlib
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .recons import read_json, write_json

TILE = 256
MAX_LEVELS = 8


def pyramid_dir(rdir: str) -> str:
    return os.path.join(rdir, "pyramid")


def level_shapes(shape, tile: int = TILE):
    out = [tuple(int(s) for s in shape)]
    while max(out[-1]) > tile and len(out) <= MAX_LEVELS:
        out.append(tuple((s + 1) // 2 for s in out[-1]))
    return out


def halve(a: np.ndarray) -> np.ndarray:
    """Average 2x2x2 blocks of (z, y, x); odd axes repeat their last voxel."""
    pad = [(0, s % 2) for s in a.shape]
    if any(p[1] for p in pad):
        a = np.pad(a, pad, mode="edge")
    z, y, x = a.shape
    return a.reshape(z // 2, 2, y // 2, 2, x // 2, 2).mean(axis=(1, 3, 5), dtype=np.float32)


def halve_streaming(src, dst, chunk_rows: int = 32, tick=None):
    """dst[k] = halve of src rows 2k, 2k+1 ..., chunk by chunk (src and dst may be memory maps). `tick(n)` is told how many source rows each chunk covered."""
    z = src.shape[0]
    for z0 in range(0, z, 2 * chunk_rows):
        z1 = min(z0 + 2 * chunk_rows, z)
        block = np.asarray(src[z0:z1], np.float32)
        if (z1 - z0) % 2 and z1 == z:                    # an odd last row: repeat it (halve() does)
            pass
        dst[z0 // 2:(z0 // 2) + (z1 - z0 + 1) // 2] = halve(block)
        if tick:
            tick(z1 - z0)


def build(rdir: str, progress=None) -> dict:
    """Build the missing levels of the Volume in `rdir`; returns the pyramid description. Safe to call again (finished levels are kept)."""
    vol = np.load(os.path.join(rdir, "volume.npy"), mmap_mode="r")
    pdir = pyramid_dir(rdir)
    os.makedirs(pdir, exist_ok=True)
    shapes = level_shapes(vol.shape)
    meta_path = os.path.join(pdir, "pyramid.json")
    meta = read_json(meta_path, {})
    meta.update(state="building", tile=TILE, levels=[{"level": k, "shape": list(s)} for k, s in enumerate(shapes)], started=meta.get("started") or time.time(), error=None)
    done = set(meta.get("done_levels", [0]))
    write_json(meta_path, meta)
    todo = [k for k in range(1, len(shapes)) if not (k in done and os.path.exists(os.path.join(pdir, f"L{k}.npy")))]
    work = {"total": float(sum(np.prod(shapes[k - 1]) for k in todo)) or 1.0, "done": 0.0, "t": 0.0}      # voxels read: the first level is nearly all of it

    def tick(k):
        per_row = float(np.prod(shapes[k - 1][1:]))

        def f(rows):
            work["done"] += rows * per_row
            if time.time() - work["t"] >= 1.0:                   # the viewer shows this as a progress bar
                work["t"] = time.time()
                write_json(meta_path, {**meta, "progress": {"done": work["done"], "total": work["total"], "level": k, "levels": len(shapes) - 1}})
        return f
    prev = vol
    for k in range(1, len(shapes)):
        path = os.path.join(pdir, f"L{k}.npy")
        if k in done and os.path.exists(path):
            prev = np.load(path, mmap_mode="r")
            continue
        tmp = path + ".tmp"
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=shapes[k])
        halve_streaming(prev, out, tick=tick(k))
        out.flush(); del out
        os.replace(tmp, path)
        prev = np.load(path, mmap_mode="r")
        done.add(k)
        meta.update(done_levels=sorted(done))
        if k == 1 or "qlo" not in meta:                  # the 16-bit range of the tiles, from a sample of the first coarse level
            s = np.asarray(prev[::2, ::2, ::2], np.float32).ravel()
            lo, hi = np.percentile(s, (0.01, 99.99))
            span = max(float(hi - lo), 1e-12)
            meta.update(qlo=float(lo - 0.25 * span), qhi=float(hi + 0.25 * span))
        write_json(meta_path, meta)
        if progress:
            progress(k, len(shapes) - 1)
    if len(shapes) == 1:                                 # a volume that already fits one tile: quantise from itself
        s = np.asarray(vol, np.float32).ravel()
        lo, hi = np.percentile(s, (0.01, 99.99)); span = max(float(hi - lo), 1e-12)
        meta.update(qlo=float(lo - 0.25 * span), qhi=float(hi + 0.25 * span))
    meta.update(state="done", finished=time.time(), done_levels=sorted(done | {0}))
    meta.pop("progress", None)
    write_json(meta_path, meta)
    return meta


def open_levels(rdir: str, meta: dict) -> dict:
    """{level: memmap} of the levels that exist."""
    out = {0: np.load(os.path.join(rdir, "volume.npy"), mmap_mode="r")}
    for k in meta.get("done_levels", []):
        if k:
            p = os.path.join(pyramid_dir(rdir), f"L{k}.npy")
            if os.path.exists(p):
                out[k] = np.load(p, mmap_mode="r")
    return out


PLANES = {"z": (0, 1, 2), "y": (1, 0, 2), "x": (2, 0, 1)}      # axis -> (fixed axis, vertical axis, horizontal axis) in (z, y, x) order


def plane_dims(shape, axis: str):
    f, v, h = PLANES[axis]
    return int(shape[v]), int(shape[h])                          # (rows, columns) of the plane


def quantise(a: np.ndarray, qlo: float, qhi: float) -> np.ndarray:
    return np.rint(np.clip((a - qlo) * (65535.0 / (qhi - qlo)), 0, 65535)).astype(np.uint16)


def tile_float(level_array: np.ndarray, axis: str, index: int, tx: int, ty: int, tile: int = TILE) -> np.ndarray:
    """One tile of a plane of a level as float32. `index` is in this level's coordinates; tx is the tile column, ty the tile row."""
    f, v, h = PLANES[axis]
    n = level_array.shape[f]
    index = min(max(int(index), 0), n - 1)
    v0, v1 = ty * tile, min((ty + 1) * tile, level_array.shape[v])
    h0, h1 = tx * tile, min((tx + 1) * tile, level_array.shape[h])
    if v0 >= v1 or h0 >= h1:
        raise IndexError("tile outside the plane")
    sl = [slice(None)] * 3
    sl[f], sl[v], sl[h] = index, slice(v0, v1), slice(h0, h1)
    return np.asarray(level_array[tuple(sl)], np.float32)        # the plane keeps (v, h) order because v < h in every case


def tile_u16(level_array: np.ndarray, axis: str, index: int, tx: int, ty: int, qlo: float, qhi: float, tile: int = TILE) -> np.ndarray:
    """One tile quantised to 16 bits over [qlo, qhi]."""
    return quantise(tile_float(level_array, axis, index, tx, ty, tile), qlo, qhi)


# ---------------------------------------------------------------- the per-axis local cache (M0 finding)
# In a C-order volume a z plane is contiguous, a y plane is rows of contiguous runs, but an x plane touches one 4-byte voxel per page: a cold x tile
# reads about 260 MB. For a big level 0 a transposed copy (x, z, y) is kept on LOCAL disk, so an x tile is contiguous too. It is disposable: a new node (or a
# cleared /tmp) has none, and the viewer rebuilds it when the Volume is used. `<copy>.json` records the size and time of the volume it was made from, so a copy
# of a Volume that has since been rewritten is never served. Nothing about it is written next to the Volume: other machines have their own disks.
X_CACHE_MIN_VOXELS = 2 ** 27
X_CACHE_KEEP_FREE = 2 * 2 ** 30          # bytes of local disk the copy must leave free


def x_cache_path(rdir: str) -> str:
    base = os.environ.get("TOMOHUB_CACHE_DIR", "/tmp/tomohub_cache")
    return os.path.join(base, hashlib.sha1(os.path.abspath(rdir).encode()).hexdigest()[:12], "L0_x.npy")


def x_cache_source(rdir: str) -> dict:
    st = os.stat(os.path.join(rdir, "volume.npy"))
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def x_cache_ready(rdir: str):
    """The path of the local copy if it exists AND belongs to the volume as it is now, else None."""
    path = x_cache_path(rdir)
    try:
        return path if os.path.exists(path) and read_json(path + ".json") == x_cache_source(rdir) else None
    except OSError:
        return None


def build_x_cache(rdir: str, min_voxels: int = X_CACHE_MIN_VOXELS, rows: int = 8):
    """Transposed copy of level 0, (x, z, y), on local disk. None for a volume small enough not to need it, or when the local disk is too full (said on stdout)."""
    vol = np.load(os.path.join(rdir, "volume.npy"), mmap_mode="r")
    z, y, x = vol.shape
    if z * y * x < min_voxels:
        return None
    if x_cache_ready(rdir):
        return x_cache_path(rdir)
    path = x_cache_path(rdir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for left in glob.glob(path + ".*.tmp"):                  # a builder that was killed leaves a file as big as the volume
        pid = left[len(path) + 1:-4]
        if pid.isdigit() and not os.path.exists(f"/proc/{pid}"):
            os.remove(left)
    need, free = z * y * x * 4 + 4096, shutil.disk_usage(os.path.dirname(path)).free
    if free < need + X_CACHE_KEEP_FREE:
        print(f"no local x copy: it needs {need / 1e9:.1f} GB and {os.path.dirname(path)} has {free / 1e9:.1f} GB free (set TOMOHUB_CACHE_DIR to a bigger local disk)")
        return None
    source = x_cache_source(rdir)                            # as it was when the reading began
    tmp = f"{path}.{os.getpid()}.tmp"
    said = [0.0]

    def tell(done):                                          # `<copy>.progress`: what the viewer shows as a progress bar while this runs
        if time.time() - said[0] >= 1.0 or done >= z:
            said[0] = time.time()
            write_json(path + ".progress", {"done": done, "total": z, "pid": os.getpid()})
    try:
        tell(0)
        dst = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(x, z, y))
        with ThreadPoolExecutor(rows) as readers:            # shared storage gives several times more to several readers than to one
            for z0 in range(0, z, rows):
                block = np.stack(list(readers.map(lambda i: np.array(vol[i], np.float32), range(z0, min(z0 + rows, z)))))
                dst[:, z0:z0 + len(block), :] = block.transpose(2, 0, 1)
                tell(z0 + len(block))
        dst.flush(); del dst
        if os.path.exists(path + ".json"):                   # never an old description beside new data
            os.remove(path + ".json")
        os.replace(tmp, path)
        write_json(path + ".json", source)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
        if os.path.exists(path + ".progress"):
            os.remove(path + ".progress")
    return path


def tile_u16_xcache(cache: np.ndarray, index: int, tx: int, ty: int, qlo: float, qhi: float, tile: int = TILE) -> np.ndarray:
    """An x-plane tile of level 0 from the transposed copy (x, z, y): rows are z, columns are y, as in the plane itself."""
    n = cache.shape[0]
    index = min(max(int(index), 0), n - 1)
    v0, v1 = ty * tile, min((ty + 1) * tile, cache.shape[1])
    h0, h1 = tx * tile, min((tx + 1) * tile, cache.shape[2])
    if v0 >= v1 or h0 >= h1:
        raise IndexError("tile outside the plane")
    a = np.asarray(cache[index, v0:v1, h0:h1], np.float32)
    return np.rint(np.clip((a - qlo) * (65535.0 / (qhi - qlo)), 0, 65535)).astype(np.uint16)
