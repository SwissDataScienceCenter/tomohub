#!/usr/bin/env python
"""M0 spike: what does this machine (the pod image) offer? CUDA, ASTRA, astra_torch laminography, off-screen 3D rendering.

Prints one JSON document; each check is independent and failures are recorded, not raised.
  python gpu_check.py                 # all checks
  python gpu_check.py --render-probe  # internal: one render attempt in this process (the parent runs it as a subprocess)
"""
import json, os, shutil, subprocess, sys, time
import numpy as np


def sphere(n, r=0.35):
    z, y, x = np.mgrid[:n, :n, :n].astype(np.float32)
    c = (n - 1) / 2
    d = np.sqrt((x - c) ** 2 + (y - c) ** 2 + (z - c) ** 2) / n
    v = (d < r).astype(np.float32)
    v += 0.5 * ((np.sqrt((x - c - 0.15 * n) ** 2 + (y - c) ** 2 + (z - c) ** 2) / n) < 0.08)  # an off-centre inclusion breaks symmetry
    return v


def check(name, fn, out):
    t0 = time.perf_counter()
    try:
        out[name] = fn()
        if isinstance(out[name], dict):
            out[name]["seconds"] = round(time.perf_counter() - t0, 2)
    except Exception as e:
        out[name] = {"error": f"{type(e).__name__}: {e}"[:400]}


def env_info():
    d = {"python": sys.version.split()[0], "nproc": os.cpu_count()}
    try:
        d["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
    except Exception as e:
        d["nvidia_smi"] = f"unavailable: {e}"
    for m in ("torch", "cupy", "astra", "astra_torch", "numba", "vtk", "pyvista", "trame", "aiohttp", "h5py"):
        try:
            mod = __import__(m)
            d[m] = getattr(mod, "__version__", "ok")
        except Exception as e:
            d[m] = f"MISSING ({type(e).__name__})"
    try:
        import torch
        d["torch_cuda"] = torch.cuda.is_available()
        d["torch_gpus"] = torch.cuda.device_count()
    except Exception:
        pass
    try:
        with open("/sys/fs/cgroup/memory.max") as f:
            d["cgroup_memory_max_GB"] = (lambda v: round(int(v) / 1e9, 1) if v.strip().isdigit() else v.strip())(f.read())
    except Exception:
        pass
    d["mem_total_GB_free_cmd"] = subprocess.run("free -g | awk 'NR==2{print $2}'", shell=True, capture_output=True, text=True).stdout.strip()
    return d


def astra_forward():
    import astra
    res = {"use_cuda": bool(astra.use_cuda()), "version": astra.__version__}
    if not res["use_cuda"]:
        return res
    n, na = 128, 180
    vol = sphere(n)
    vg = astra.create_vol_geom(n, n, n)
    pg = astra.create_proj_geom("parallel3d", 1.0, 1.0, n, n, np.linspace(0, np.pi, na, endpoint=False))
    t0 = time.perf_counter()
    pid, proj = astra.create_sino3d_gpu(vol, pg, vg)
    astra.data3d.delete(pid)
    res["forward_128cube_180angles_s"] = round(time.perf_counter() - t0, 3)
    res["proj_shape_rows_angles_cols"] = list(proj.shape)
    res["proj_max"] = float(proj.max())
    return res


def lamino_fbp():
    import torch, astra
    from astra_torch import lamino
    if not astra.use_cuda():
        return {"skipped": "no CUDA"}
    n, na = 96, 180
    vol = sphere(n)
    ang = np.linspace(0, 180, na, endpoint=False)
    vg = astra.create_vol_geom(n, n, n)
    pg = astra.create_proj_geom("parallel3d", 1.0, 1.0, n, n, np.deg2rad(ang))
    pid, proj = astra.create_sino3d_gpu(vol, pg, vg)
    astra.data3d.delete(pid)
    projs = torch.from_numpy(np.ascontiguousarray(proj.transpose(1, 0, 2))).float()  # (V, R, C)
    out = {}
    for lam in (90.0,):
        t0 = time.perf_counter()
        rec = lamino.fbp_reconstruction_masked(projs, ang, lamino_angle_deg=lam, voxel_size_mm=1.0, vol_shape=(n, n, n), det_spacing_mm=1.0, filter_type="ram-lak")
        torch.cuda.synchronize()
        rec = rec.detach().cpu().numpy()
        best = None
        for perm in [(0, 1, 2), (2, 1, 0), (1, 0, 2), (0, 2, 1), (1, 2, 0), (2, 0, 1)]:
            r = np.transpose(rec, perm)
            if r.shape != vol.shape:
                continue
            c = float(np.corrcoef(r.ravel(), vol.ravel())[0, 1])
            if best is None or c > best[1]:
                best = (perm, c)
        out[f"lamino_angle_{lam}"] = {"seconds": round(time.perf_counter() - t0, 2), "rec_shape": list(rec.shape), "finite": bool(np.isfinite(rec).all()),
                                      "best_axis_permutation": best[0] if best else None, "corr_with_phantom": round(best[1], 3) if best else None}
    return out


def render_probe():
    import pyvista as pv
    pv.OFF_SCREEN = True
    n = 256
    vol = pv.ImageData(dimensions=(n, n, n))
    vol.point_data["v"] = sphere(n).ravel(order="F")
    p = pv.Plotter(off_screen=True, window_size=(512, 512))
    p.add_volume(vol, scalars="v", opacity=[0, 0.0, 0.5, 1.0] * 16)
    p.render()
    caps = p.ren_win.ReportCapabilities()
    renderer = [l.strip() for l in caps.splitlines() if "renderer" in l.lower() or "vendor" in l.lower()]
    ts = []
    for i in range(5):
        p.camera.azimuth = 15 * (i + 1)  # a changed camera forces a real draw (T6: screenshot alone returns the last frame)
        t0 = time.perf_counter()
        p.render()
        img = p.screenshot(return_img=True)
        ts.append(time.perf_counter() - t0)
    print(json.dumps({"ok": True, "window_class": p.ren_win.GetClassName(), "gl_renderer": renderer[:3], "screenshot_s_median": round(float(np.median(ts)), 3),
                      "image_nonblank": bool(img.std() > 1)}))


def render_all():
    configs = [("default", {}, None)]
    configs.append(("egl", {"VTK_DEFAULT_OPENGL_WINDOW": "vtkEGLRenderWindow"}, None))
    if shutil.which("xvfb-run"):
        configs.append(("xvfb", {}, ["xvfb-run", "-a", "-s", "-screen 0 1280x1024x24"]))
    res = {}
    for name, env, prefix in configs:
        cmd = (prefix or []) + [sys.executable, os.path.abspath(__file__), "--render-probe"]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env={**os.environ, **env})
            line = [l for l in r.stdout.splitlines() if l.startswith("{")]
            res[name] = json.loads(line[-1]) if line and r.returncode == 0 else {"ok": False, "returncode": r.returncode, "stderr_tail": r.stderr[-300:]}
        except Exception as e:
            res[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
    return res


def main():
    if "--render-probe" in sys.argv:
        render_probe()
        return
    out = {}
    check("environment", env_info, out)
    check("astra_forward", astra_forward, out)
    check("lamino_fbp", lamino_fbp, out)
    check("render", render_all, out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
