"""The 3D renderer (M5c): a worker process that draws the Ortho view and the Volume panel with VTK, off screen. It is a separate process (ADR 0002): a GL driver crash or a missing
library must never take the viewer down, and the GL context lives in one thread of one process. The viewer talks to it through `gl3d.Renderer` (JSON line in, JSON line + PNG bytes out).

The window is EGL on a GPU node (the pod has the NVIDIA EGL stack; measured in M5c: renderer string "NVIDIA A100"), OSMesa (software, CPU) elsewhere. TOMOHUB_GL = egl | osmesa
| auto (default: egl when the NVIDIA EGL library is installed, else whatever VTK offers by default, which is OSMesa with the `vtk-osmesa` wheel).

Requests (all arrays are read from .npy files, memory-mapped; the caller has chosen a pyramid level small enough to draw):
  {"op": "hello"}                                  -> {"ok", "renderer", "window", "vtk"}
  {"op": "ortho", "volume": path, "scale": s, "cursor": [z, y, x] (level-0 voxels), "range": [lo, hi], "lut": 256x3 uint8 list, "size": [w, h], "camera": {...},
   "windows": {"z": [x0, y0, x1, y1], ...} (level-0 voxels, optional), "title": str, "background": dark|light}
  {"op": "volume", "volume": path, "scale": s, "mode": volume|iso, "range": [lo, hi], "lut": ..., "opacity": 0..1, "threshold": 0..1, "levels": [..] or null,
   "size": [w, h], "camera": {...}, "title": str, "background": ...}
`scale` = 2^level: the world is measured in level-0 voxels, x right, y forward, z up (z is the detector row)."""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

_vtk = None
_cache: dict = {}


def vtk():
    global _vtk
    if _vtk is None:
        mode = os.environ.get("TOMOHUB_GL", "auto")
        has_nvidia_egl = any(os.path.exists(d + "/libEGL_nvidia.so.0") for d in ("/usr/lib/x86_64-linux-gnu", "/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib"))
        if mode == "egl" or (mode == "auto" and has_nvidia_egl):
            os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkEGLRenderWindow")
        elif mode == "osmesa":
            os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkOSOpenGLRenderWindow")
        import vtk as v
        v.vtkObject.GlobalWarningDisplayOff()
        _vtk = v
    return _vtk


def numpy_to_vtk_image(a: np.ndarray, spacing: float, dtype=None):
    """A vtkImageData of a (z, y, x) array (x fastest, as VTK wants), voxel size `spacing` in world units."""
    v = vtk()
    from vtk.util import numpy_support as ns
    img = v.vtkImageData()
    img.SetDimensions(a.shape[2], a.shape[1], a.shape[0])
    img.SetSpacing(spacing, spacing, spacing)
    arr = ns.numpy_to_vtk(np.ascontiguousarray(a).ravel(order="C"), deep=True, array_type=dtype or v.VTK_FLOAT)
    img.GetPointData().SetScalars(arr)
    return img


def camera_pose(ren, bounds, cam: dict, size):
    """z up; azimuth turns about z (0 = looking along +y from -y... measured from the -y side), elevation above the xy plane; zoom 1 fits the box; pan moves the point looked at
    (and the eye with it) away from the box centre, in half box diagonals."""
    v = vtk()
    cx, cy, cz = [(bounds[2 * i] + bounds[2 * i + 1]) / 2 for i in range(3)]
    r = 0.5 * math.sqrt(sum((bounds[2 * i + 1] - bounds[2 * i]) ** 2 for i in range(3))) or 1.0
    az, el, zoom = math.radians(cam.get("azimuth", 35.0)), math.radians(cam.get("elevation", 25.0)), float(cam.get("zoom", 1.0))
    px, py, pz = cam.get("pan") or (0.0, 0.0, 0.0)
    cx, cy, cz = cx + px * r, cy + py * r, cz + pz * r
    c = ren.GetActiveCamera()
    c.SetViewUp(0, 0, 1)
    c.SetFocalPoint(cx, cy, cz)
    d = r / math.sin(math.radians(c.GetViewAngle() / 2)) / max(zoom, 1e-3) * (0.62 if size[0] >= size[1] else 0.62 * size[1] / size[0] * 1.0)
    c.SetPosition(cx + d * math.cos(el) * math.sin(az), cy - d * math.cos(el) * math.cos(az), cz + d * math.sin(el))
    ren.ResetCameraClippingRange()


def new_window(size, background):
    v = vtk()
    ren, rw = v.vtkRenderer(), v.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetMultiSamples(0)
    rw.AddRenderer(ren)
    rw.SetSize(int(size[0]), int(size[1]))
    ren.SetBackground(*((0.93, 0.93, 0.93) if background == "light" else (0.11, 0.11, 0.12)))
    return ren, rw


def to_png(rw) -> bytes:
    v = vtk()
    f = v.vtkWindowToImageFilter()
    f.SetInput(rw)
    f.ReadFrontBufferOff()
    f.Update()
    w = v.vtkPNGWriter()
    w.SetWriteToMemory(1)
    w.SetInputConnection(f.GetOutputPort())
    w.Write()
    from vtk.util import numpy_support as ns
    return bytes(ns.vtk_to_numpy(w.GetResult()))


def add_text(ren, text, color):
    v = vtk()
    t = v.vtkTextActor()
    t.SetInput(text)
    p = t.GetTextProperty()
    p.SetFontSize(13)
    p.SetColor(*color)
    t.SetPosition(8, 6)
    ren.AddViewProp(t)


def outline(ren, bounds, color, width=1.5):
    v = vtk()
    o = v.vtkOutlineSource()
    o.SetBounds(*bounds)
    m = v.vtkPolyDataMapper()
    m.SetInputConnection(o.GetOutputPort())
    a = v.vtkActor()
    a.SetMapper(m)
    a.GetProperty().SetColor(*color)
    a.GetProperty().SetLineWidth(width)
    a.GetProperty().LightingOff()
    ren.AddActor(a)


def load(path: str) -> np.ndarray:
    key = (path, os.path.getmtime(path))
    if key not in _cache:
        if len(_cache) > 3:
            _cache.pop(next(iter(_cache)))
        _cache[key] = np.load(path, mmap_mode="r")
    return _cache[key]


def window_rgb(img: np.ndarray, lo: float, hi: float, lut: np.ndarray) -> np.ndarray:
    idx = np.clip((np.asarray(img, np.float32) - lo) / max(hi - lo, 1e-30) * 255.0, 0, 255).astype(np.uint8)
    return lut[idx]


# ---------------------------------------------------------------------------------------------------------------- Ortho view
PLANE_COLOURS = {"z": (0.9, 0.3, 0.3), "y": (0.3, 0.8, 0.3), "x": (0.35, 0.5, 1.0)}


def render_ortho(req: dict) -> bytes:
    v = vtk()
    vol = load(req["volume"])
    s = float(req["scale"])
    nz, ny, nx = vol.shape
    lo, hi = req["range"]
    lut = np.asarray(req["lut"], np.uint8).reshape(256, 3)
    cz, cy, cx = (min(max(int(round(c / s - 0.5)), 0), n - 1) for c, n in zip(req["cursor"], vol.shape))   # level-0 voxel index -> level index
    size = req["size"]
    ren, rw = new_window(size, req.get("background", "dark"))
    W, H, D = nx * s, ny * s, nz * s                                    # world extent (level-0 voxels)
    planes = {"z": (np.asarray(vol[cz]), (0, 0, 0)), "y": (np.asarray(vol[:, cy, :]), (0, 0, 0)), "x": (np.asarray(vol[:, :, cx]), (0, 0, 0))}
    pos = {"z": (cz + 0.5) * s, "y": (cy + 0.5) * s, "x": (cx + 0.5) * s}
    for name, (img, _) in planes.items():
        rgb = window_rgb(img, lo, hi, lut)                                  # (rows, cols, 3)
        im = v.vtkImageData()
        im.SetDimensions(rgb.shape[1], rgb.shape[0], 1)
        im.SetSpacing(s, s, s)
        im.SetOrigin(s / 2, s / 2, 0)
        from vtk.util import numpy_support as ns
        im.GetPointData().SetScalars(ns.numpy_to_vtk(np.ascontiguousarray(rgb).reshape(-1, 3), deep=True, array_type=v.VTK_UNSIGNED_CHAR))
        act = v.vtkImageActor()
        act.GetMapper().SetInputData(im)
        act.InterpolateOn()
        m = v.vtkMatrix4x4()
        m.Identity()
        if name == "z":              # image (u = x, v = y) at height z
            m.SetElement(2, 3, pos["z"])
        elif name == "y":            # image (u = x, v = z) at y
            for i, row in enumerate(((1, 0, 0, 0), (0, 0, 0, pos["y"]), (0, 1, 0, 0))):
                for j, val in enumerate(row):
                    m.SetElement(i, j, val)
        else:                        # image (u = y, v = z) at x
            for i, row in enumerate(((0, 0, 0, pos["x"]), (1, 0, 0, 0), (0, 1, 0, 0))):
                for j, val in enumerate(row):
                    m.SetElement(i, j, val)
        act.SetUserMatrix(m)
        ren.AddActor(act)
    # frames: the volume's box, and each plane's border in its colour; the part of each plane visible in the Slice viewer in yellow
    outline(ren, (0, W, 0, H, 0, D), (0.7, 0.7, 0.7), 1.0)
    outline(ren, (0, W, 0, H, pos["z"], pos["z"]), PLANE_COLOURS["z"], 2.0)
    outline(ren, (0, W, pos["y"], pos["y"], 0, D), PLANE_COLOURS["y"], 2.0)
    outline(ren, (pos["x"], pos["x"], 0, H, 0, D), PLANE_COLOURS["x"], 2.0)
    for name, w in (req.get("windows") or {}).items():
        x0, y0, x1, y1 = w
        if name == "z":
            b = (x0, x1, y0, y1, pos["z"], pos["z"])
        elif name == "y":
            b = (x0, x1, pos["y"], pos["y"], y0, y1)
        else:
            b = (pos["x"], pos["x"], x0, x1, y0, y1)
        outline(ren, b, (1.0, 0.92, 0.15), 2.5)
    camera_pose(ren, (0, W, 0, H, 0, D), req.get("camera") or {}, size)
    add_text(ren, req.get("title", ""), (0.85, 0.85, 0.85) if req.get("background", "dark") != "light" else (0.2, 0.2, 0.2))
    rw.Render()
    png = to_png(rw)
    rw.Finalize()
    return png


# ---------------------------------------------------------------------------------------------------------------- Volume panel
def render_volume(req: dict) -> bytes:
    v = vtk()
    vol = load(req["volume"])
    s = float(req["scale"])
    lo, hi = req["range"]
    lut = np.asarray(req["lut"], np.uint8).reshape(256, 3)
    size = req["size"]
    ren, rw = new_window(size, req.get("background", "dark"))
    arr = np.asarray(vol, np.float32)
    img = numpy_to_vtk_image(arr, s)
    img.SetOrigin(s / 2, s / 2, s / 2)
    nz, ny, nx = vol.shape
    bounds = (0, nx * s, 0, ny * s, 0, nz * s)
    if req.get("mode", "volume") == "iso":
        levels = req.get("levels") or [lo + 0.5 * (hi - lo)]
        for k, lev in enumerate(levels):
            f = v.vtkFlyingEdges3D()
            f.SetInputData(img)
            f.SetValue(0, float(lev))
            f.ComputeNormalsOn()
            f.ComputeGradientsOff()
            m = v.vtkPolyDataMapper()
            m.SetInputConnection(f.GetOutputPort())
            m.ScalarVisibilityOff()
            a = v.vtkActor()
            a.SetMapper(m)
            c = lut[int(np.clip((lev - lo) / max(hi - lo, 1e-30) * 255, 0, 255))] / 255.0
            a.GetProperty().SetColor(float(c[0]), float(c[1]), float(c[2]))
            a.GetProperty().SetOpacity(float(req.get("opacity", 1.0)) if len(levels) > 1 else 1.0 * float(req.get("opacity", 1.0)))
            a.GetProperty().SetSpecular(0.3)
            a.GetProperty().SetSpecularPower(20)
            ren.AddActor(a)
    else:
        m = v.vtkSmartVolumeMapper()
        m.SetInputData(img)
        m.SetRequestedRenderModeToDefault()
        ctf, otf = v.vtkColorTransferFunction(), v.vtkPiecewiseFunction()
        thr, op = float(req.get("threshold", 0.3)), float(req.get("opacity", 0.6))
        for i in range(0, 256, 8):
            val = lo + (hi - lo) * i / 255.0
            ctf.AddRGBPoint(val, *(lut[i] / 255.0))
            t = i / 255.0
            otf.AddPoint(val, 0.0 if t <= thr else 1.0 - math.exp(-op * op * ((t - thr) / max(1 - thr, 1e-6)) ** 1.5))   # per unit distance L / 130: the browser's law, sigma = 130 op^2 ramp / L
        otf.AddPoint(hi, 1.0 - math.exp(-op * op))
        p = v.vtkVolumeProperty()
        p.SetColor(ctf)
        p.SetScalarOpacity(otf)
        p.SetInterpolationTypeToLinear()
        p.ShadeOff()
        p.SetScalarOpacityUnitDistance(max(nx * s, ny * s, nz * s) / 130.0)
        vo = v.vtkVolume()
        vo.SetMapper(m)
        vo.SetProperty(p)
        ren.AddVolume(vo)
    outline(ren, bounds, (0.7, 0.7, 0.7), 1.0)
    camera_pose(ren, bounds, req.get("camera") or {}, size)
    add_text(ren, req.get("title", ""), (0.85, 0.85, 0.85) if req.get("background", "dark") != "light" else (0.2, 0.2, 0.2))
    rw.Render()
    png = to_png(rw)
    rw.Finalize()
    return png


def hello() -> dict:
    v = vtk()
    ren, rw = new_window((64, 64), "dark")
    rw.Render()
    caps = rw.ReportCapabilities().split("\n")
    name = rw.GetClassName()
    rw.Finalize()
    return {"window": name, "renderer": next((c.split(":", 1)[1].strip() for c in caps if "renderer string" in c), "?"), "vtk": v.vtkVersion.GetVTKVersion()}


def handle(req: dict):
    op = req["op"]
    if op == "hello":
        return None, hello()
    t = time.time()
    png = render_ortho(req) if op == "ortho" else render_volume(req)
    return png, {"seconds": round(time.time() - t, 3)}


def main():
    out = os.fdopen(os.dup(1), "wb")                                  # the protocol channel; anything else that prints to stdout (a driver, a library) goes to stderr instead
    os.dup2(2, 1)
    for line in sys.stdin.buffer:
        try:
            png, info = handle(json.loads(line))
            head = json.dumps({"ok": True, "n": len(png or b""), "info": info}).encode()
            out.write(head + b"\n" + (png or b""))
        except Exception as e:                                      # a bad request or a missing library is reported, the worker stays up
            out.write(json.dumps({"ok": False, "n": 0, "error": f"{type(e).__name__}: {str(e)[:300]}"}).encode() + b"\n")
        out.flush()


if __name__ == "__main__":
    main()
