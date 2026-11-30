#!/usr/bin/env python
"""M0 spike: what do orthogonal slices and the pyramid cost on a large float32 volume?

Volume layout (nz, ny, nx), C order, as np.save writes it. Compares a plain .npy (memmap) with a chunked
HDF5 copy. Prints one JSON document; progress goes to stderr.

  python io_bench.py --dir /mydata/sdate/shared/tomohub/spike --shape 250,1000,1000          # sandbox, 1 GB
  python io_bench.py --dir /mydata/sdate/shared/tomohub/spike --shape 1000,2000,2000 --keep  # stress case, 16 GB
"""
import argparse, json, os, sys, time
import numpy as np
import h5py


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def drop_cache(path):
    """Ask the kernel to forget the cached pages of `path` (works for clean pages, also on NFS clients)."""
    try:
        fd = os.open(path, os.O_RDWR)
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    except Exception as e:
        log("drop_cache failed:", e)


def make_npy(path, shape, block=16):
    nz, ny, nx = shape
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float32)
    r = np.hypot(yy - ny / 2, xx - nx / 2) / (min(ny, nx) / 2)
    disk = np.clip(1 - r ** 2, 0, None)
    for z0 in range(0, nz, block):
        z1 = min(nz, z0 + block)
        zz = np.arange(z0, z1, dtype=np.float32)[:, None, None]
        blk = disk[None] * (0.6 + 0.4 * np.sin(zz / 23.0 + r[None] * 9)) + 0.05 * rng.standard_normal((z1 - z0, ny, nx), dtype=np.float32)
        mm[z0:z1] = blk.astype(np.float32)
    mm.flush()
    del mm


def make_h5(path, npy_path, chunks):
    src = np.load(npy_path, mmap_mode="r")
    nz = src.shape[0]
    step = chunks[0]
    with h5py.File(path, "w") as f:
        d = f.create_dataset("data", shape=src.shape, dtype=np.float32, chunks=chunks)
        for z0 in range(0, nz, step):
            d[z0:z0 + step] = src[z0:z0 + step]


def timed_slice(get, axis, idx, shape, budget_s):
    """Read one full slice in z-blocks so a hopeless read can be cut off and extrapolated.
    `get(zs, ys, xs)` returns the sub-array; slices are along `axis`. Returns (seconds, fraction_done, extrapolated_seconds)."""
    nz, ny, nx = shape
    t0 = time.perf_counter()
    done = 0
    if axis == 0:
        get(slice(idx, idx + 1), slice(None), slice(None)); done = nz  # a single contiguous plane
        dt = time.perf_counter() - t0
        return dt, 1.0, dt
    blk = 16
    for z0 in range(0, nz, blk):
        z1 = min(nz, z0 + blk)
        if axis == 1:
            get(slice(z0, z1), slice(idx, idx + 1), slice(None))
        else:
            get(slice(z0, z1), slice(None), slice(idx, idx + 1))
        done = z1
        dt = time.perf_counter() - t0
        if dt > budget_s and done < nz:
            return dt, done / nz, dt * nz / done
    dt = time.perf_counter() - t0
    return dt, 1.0, dt


def cold_sequential(path, nbytes=256 << 20):
    """MB/s of a cold sequential read of the file's first `nbytes`: what any full pass over the file costs per byte."""
    drop_cache(path)
    fd = os.open(path, os.O_RDONLY)
    t0 = time.perf_counter(); n = 0
    while n < nbytes:
        b = os.read(fd, 16 << 20)
        if not b:
            break
        n += len(b)
    os.close(fd)
    return round(n / (time.perf_counter() - t0) / 1e6, 1)


def bench_reader(name, get, shape, path, budget_s):
    out = {"cold_sequential_MBps": cold_sequential(path)}
    log(f"  {name} cold sequential read: {out['cold_sequential_MBps']} MB/s")
    for axis in (0, 1, 2):
        idx = shape[axis] // 2
        for state in ("cold", "warm"):
            if state == "cold":
                drop_cache(path)
            dt, frac, extra = timed_slice(get, axis, idx, shape, budget_s)
            out[f"axis{axis}_{state}_s"] = round(extra, 3)
            if frac < 1.0:
                out[f"axis{axis}_{state}_note"] = f"cut off at {dt:.1f}s with {frac:.1%} done; value is extrapolated"
            log(f"  {name} axis{axis} {state}: {extra:.3f}s" + ("" if frac == 1.0 else f" (extrapolated from {frac:.1%})"))
    # a decimated preview: every 8th sample of the slice
    for axis in (0, 1, 2):
        idx = shape[axis] // 2
        drop_cache(path)
        t0 = time.perf_counter()
        sl = [slice(None, None, 8)] * 3
        sl[axis] = slice(idx, idx + 1)
        get(*sl)
        out[f"axis{axis}_decimated8_cold_s"] = round(time.perf_counter() - t0, 3)
        log(f"  {name} axis{axis} decimated(8) cold: {out[f'axis{axis}_decimated8_cold_s']}s")
    return out


def build_pyramid(npy_path, out_dir, levels, block=32):
    """Level 1 from level 0 by 2x2x2 mean, streaming in z-blocks; deeper levels from the previous one. Returns timings."""
    src = np.load(npy_path, mmap_mode="r")
    timings = {}
    prev = src
    prev_path = npy_path
    for lv in range(1, levels + 1):
        nz, ny, nx = (s // 2 for s in prev.shape)
        path = os.path.join(out_dir, f"level{lv}.npy")
        dst = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(nz, ny, nx))
        t0 = time.perf_counter()
        t_read = t_comp = 0.0
        for z0 in range(0, nz, block):
            z1 = min(nz, z0 + block)
            t1 = time.perf_counter()
            a = np.array(prev[2 * z0:2 * z1, :2 * ny, :2 * nx])
            t2 = time.perf_counter()
            # 2x2x2 mean as three pairwise halvings (an order of magnitude faster than reshape + mean over 3 axes)
            a = (a[0::2] + a[1::2]) * np.float32(0.5)
            a = (a[:, 0::2] + a[:, 1::2]) * np.float32(0.5)
            a = (a[:, :, 0::2] + a[:, :, 1::2]) * np.float32(0.5)
            dst[z0:z1] = a
            t_read += t2 - t1
            t_comp += time.perf_counter() - t2
        dst.flush()
        dt = time.perf_counter() - t0
        gb = os.path.getsize(prev_path) / 1e9
        timings[f"level{lv}"] = {"shape": [nz, ny, nx], "seconds": round(dt, 2), "read_s": round(t_read, 2), "compute_and_write_s": round(t_comp, 2),
                                 "read_GB": round(gb, 2), "overall_GBps": round(gb / dt, 3)}
        log(f"  pyramid level {lv} {nz}x{ny}x{nx}: {dt:.1f}s total (read {t_read:.1f}s, compute+write {t_comp:.1f}s; {gb / dt:.2f} GB/s overall)")
        prev = np.load(path, mmap_mode="r")
        prev_path = path
    return timings


def read_npy(z, y, x, _path=[None]):
    """One slab through a fresh memmap that is closed again, so no mapping keeps pages alive between reads."""
    mm = np.load(read_npy.path, mmap_mode="r")
    out = np.array(mm[z, y, x])
    del mm
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--shape", default="250,1000,1000")
    ap.add_argument("--levels", type=int, default=4)
    ap.add_argument("--chunks", default="64,64,64")
    ap.add_argument("--budget", type=float, default=20.0, help="seconds after which a slow full-slice read is cut off and extrapolated")
    ap.add_argument("--keep", action="store_true", help="keep the generated files")
    ap.add_argument("--skip-h5", action="store_true")
    a = ap.parse_args()
    shape = tuple(int(s) for s in a.shape.split(","))
    chunks = tuple(int(s) for s in a.chunks.split(","))
    os.makedirs(a.dir, exist_ok=True)
    npy = os.path.join(a.dir, "vol.npy")
    h5 = os.path.join(a.dir, "vol.h5")
    res = {"shape": shape, "GB": round(np.prod(shape) * 4 / 1e9, 2), "dir": a.dir}

    t0 = time.perf_counter(); log("writing npy ..."); make_npy(npy, shape)
    res["write_npy_s"] = round(time.perf_counter() - t0, 1)
    read_npy.path = npy
    log("== npy memmap"); res["npy"] = bench_reader("npy", read_npy, shape, npy, a.budget)
    # opening the memmap each call keeps the benchmark honest about the cost of an open
    if not a.skip_h5:
        t0 = time.perf_counter(); log("writing chunked hdf5 ..."); make_h5(h5, npy, chunks)
        res["write_h5_s"] = round(time.perf_counter() - t0, 1)
        res["h5_chunks"] = chunks
        with h5py.File(h5, "r") as f:
            d = f["data"]
            log("== hdf5 chunked"); res["h5"] = bench_reader("h5", lambda z, y, x: d[z, y, x], shape, h5, a.budget)
    log("== pyramid"); drop_cache(npy)
    res["pyramid"] = build_pyramid(npy, a.dir, a.levels)
    print(json.dumps(res, indent=1))
    if not a.keep:
        for f in [npy, h5] + [os.path.join(a.dir, f"level{i}.npy") for i in range(1, a.levels + 1)]:
            if os.path.exists(f):
                os.remove(f)


if __name__ == "__main__":
    main()
