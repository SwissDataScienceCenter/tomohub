#!/usr/bin/env python
"""M0 spike: does cold read throughput scale with parallel readers (NFS), and how fast is the pod's local disk?
  python io_parallel.py --nfs FILE --local-dir DIR --out result.json"""
import argparse, json, os, sys, threading, time

MB = 1 << 20


def drop(path):
    fd = os.open(path, os.O_RDWR); os.fsync(fd); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)


def read_region(path, off, n, bs=16 * MB):
    fd = os.open(path, os.O_RDONLY); got = 0
    while got < n:
        b = os.pread(fd, min(bs, n - got), off + got)
        if not b:
            break
        got += len(b)
    os.close(fd)
    return got


def parallel(path, nthreads, per=256 * MB, start=0, bs=16 * MB):
    size = os.path.getsize(path)
    drop(path)
    res = [0] * nthreads
    def run(i):
        res[i] = read_region(path, (start + i * per) % (size - per), per, bs)
    ts = [threading.Thread(target=run, args=(i,)) for i in range(nthreads)]
    t0 = time.perf_counter()
    [t.start() for t in ts]; [t.join() for t in ts]
    dt = time.perf_counter() - t0
    return round(sum(res) / dt / 1e6, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nfs", required=True); ap.add_argument("--local-dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {"nfs_file": a.nfs}
    out["nfs_MBps_by_threads"] = {n: parallel(a.nfs, n, start=(n % 7) * 2 * 1024 * MB) for n in (1, 2, 4, 8, 16, 32)}
    out["nfs_MBps_1thread_blocksize"] = {f"{bs // MB}MB": parallel(a.nfs, 1, per=256 * MB, start=11 * 1024 * MB, bs=bs) for bs in (1 * MB, 4 * MB, 64 * MB)}
    os.makedirs(a.local_dir, exist_ok=True)
    lp = os.path.join(a.local_dir, "local_test.bin")
    t0 = time.perf_counter()
    with open(lp, "wb") as f:
        blk = os.urandom(64 * MB)
        for _ in range(64):  # 4 GB
            f.write(blk)
        f.flush(); os.fsync(f.fileno())
    out["local_write_MBps"] = round(4096 / (time.perf_counter() - t0), 1)
    out["local_MBps_by_threads"] = {n: parallel(lp, n, per=256 * MB) for n in (1, 4, 16)}
    os.remove(lp)
    out["local_dir_df"] = os.popen(f"df -h {a.local_dir} | tail -1").read().strip()
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
