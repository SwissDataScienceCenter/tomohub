#!/bin/bash
# M5c probe: is there a GL context for server-side 3D on a GPU pod? Reports what is installed and tries an offscreen VTK render by EGL and by OSMesa.
echo "== nvidia"; nvidia-smi -L 2>&1 | head -3
echo "== EGL / GL / OSMesa libraries"; ldconfig -p | grep -iE "libEGL|libGL\.|libOSMesa|libnvidia-egl|libGLX_nvidia|libnvidia-glcore" | head -20
ls /usr/share/glvnd/egl_vendor.d 2>&1 | head; ls /etc/glvnd/egl_vendor.d 2>&1 | head
echo "== env"; env | grep -iE "NVIDIA|EGL|GL" | head
python -m pip install --quiet pyvista vtk 2>&1 | tail -2
python - <<'PY'
import os, time
for platform in ("egl", "osmesa", "default"):
    os.environ.pop("VTK_DEFAULT_OPENGL_WINDOW", None)
    if platform == "egl": os.environ["VTK_DEFAULT_OPENGL_WINDOW"] = "vtkEGLRenderWindow"
    if platform == "osmesa": os.environ["VTK_DEFAULT_OPENGL_WINDOW"] = "vtkOSOpenGLRenderWindow"
    code = f"""
import time, numpy as np, pyvista as pv
pv.OFF_SCREEN = True
t = time.time()
pl = pv.Plotter(off_screen=True, window_size=(512, 512))
g = pv.ImageData(dimensions=(64, 64, 64)); g.point_data['v'] = np.random.rand(64**3)
pl.add_volume(g, scalars='v')
pl.show(auto_close=False)
img = pl.screenshot(None, return_img=True)
print('{platform}: OK', img.shape, 'render+init %.2fs' % (time.time() - t))
try:
    print('renderer:', pl.render_window.ReportCapabilities().split(chr(10))[0:6])
except Exception as e: print('caps', e)
"""
    import subprocess, sys
    r = subprocess.run([sys.executable, "-c", code], env=os.environ, capture_output=True, text=True, timeout=180)
    print(f"== {platform}: rc={r.returncode}"); print((r.stdout + r.stderr)[-900:])
PY
