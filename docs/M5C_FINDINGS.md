# M5c findings: Ortho view and Volume panel (3D)

2026-11-29. Plan: [M5_PLAN.md](M5_PLAN.md). Measured first, as the plan said: is there a GL context on the GPU pod?

## The GL question (open since M0)
- **Yes, EGL works on the A100 pod** (`spike/pod_egl.sh`): the NVIDIA EGL libraries are installed (`libEGL_nvidia`, `libnvidia-eglcore`, glvnd vendor file `10_nvidia.json`), `pip install vtk` (9.7.2) with `VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow` gives `OpenGL renderer string: NVIDIA A100 80GB PCIe/PCIe/SSE2`. OSMesa (software, llvmpipe) also works there. The default VTK window falls back to X11 and fails with no display, so the renderer sets EGL explicitly when the NVIDIA EGL library exists.
- **The CPU sandbox has no OSMesa or EGL library**; the `vtk-osmesa` wheel (from `wheels.vtk.org`, VTK 9.3.1, bundles Mesa) works there with raw `vtk` (llvmpipe). Do not install it next to the ordinary `vtk` wheel (two packages named `vtk` in one environment segfault, which is how it was found). PyVista was not used: it adds a dependency chain and the renderer needs only a few VTK classes. ADR 0001 said "PyVista shown through trame"; trame is not in this code base (M1 decision), so the 3D pictures are server-drawn PNGs like every other non-slice panel.

## What exists
- **`render3d.py` worker + `gl3d.py` client**: one persistent `python -m tomohub.render3d` process (JSON request in, JSON header + PNG out), so a GL or driver crash, a missing library or a bad request never takes the viewer down; a crashed worker is restarted by the next request; a missing VTK gives `render3d_unavailable` with the install hint and the panel shows it. `TOMOHUB_3D_PYTHON` names another interpreter for the worker, `TOMOHUB_GL = egl | osmesa | auto`.
- **Data**: the finest pyramid level whose largest side is at most `max_side` (default 512 with a GPU renderer, 256 without; the design budgets). If the pyramid has no level that small (a small volume has none beyond 0, or the coarsest level is still big), further halvings of the coarsest level are made once and kept in `recons/<id>/view3d/`. file_4 r1 (256 x 2016 x 2016): level 2 (64 x 504 x 504) on the GPU, level 3 on the CPU.
- **Ortho view** (`ortho`): the three Orthoslices as textured planes in space, the volume's box, each plane's border in its colour, and, from the linked Slice viewer (`viewer: "p17"`), its Cursor, colour range and colormap and **the part of each plane visible at its current zoom outlined in yellow**. The viewer saves that window as `visible` (level-0 voxels) when its zoom or pan is saved.
- **Volume panel** (`volume3d`): `mode` volume (volume rendering: colour from the colormap over `range`, opacity ramp above `threshold` up to `opacity`) or iso (shaded surfaces at `levels`, default the middle of the range). Works on Fourier volumes (`recon: "f1"`).
- **Camera**: `camera {azimuth, elevation, zoom}` (z up), validated; drag turns the view, the wheel zooms, double-click resets. While dragging, half-size pictures are requested ack-gated (one in flight, the newest camera wins; a `cam=` query changes the picture only, not the Scene); on release the camera is saved and the full-size picture reloads. The agent's `snapshot` and `describe` work on both panels (describe names the renderer).

## Timings
| | A100 pod (EGL) | CPU sandbox (llvmpipe) |
|---|---|---|
| Ortho view, 900 x 600, warm | 0.09 s (first request 3.9 s: EGL start + level load) | 0.14 s |
| Volume rendering, warm | 0.18-0.22 s (level 2, 64 x 504 x 504) | 0.75 s (level 3), 0.21 s at half size (what a drag requests) |
| Iso-surface, warm | 0.35 s | not measured |
| Fourier crop f1, volume rendering, warm | 0.15 s | |
| volume rendering at max_side 1024 (128 x 1008 x 1008) | 16 s (cold) | |
Dragging is therefore interactive on both; the budgets of the design (Ortho view and Volume panel at the displayed size, Snapshot under 2 s on CPU) are met.

## file_4
Volume rendering of r1 shows the slab (the bright tilted plate) in the tube; the Ortho view with p17's cursor and zoom shows its window outlined on the three planes. Pictures: `/mydata/sdate/shared/tomohub/m5c_pod/` (ortho_r1, volume_r1, iso_r1, volume_fourier_f1, volume_r1_1024). The live scene has p27 (ortho of p17) and p28 (volume rendering of r1).

## Also settled in this part: the full-size Fourier volumes of file_4
Run in the foreground on the pod (`spike/pod_m5b.sh`): both 256 x 2016 x 2016 transforms take 200-240 s on the GPU path (peak host memory 17 GB). The earlier run through the hub (`pod_m5.py`) ended as "interrupted" with no traceback and **the cause is not understood**: the same worker runs fine when started by the hub on this machine and in the foreground on the pod. Suspects: the hub's worker bookkeeping in a pod, or the pod ending its processes. Fourier volumes f3 (r1) and f4 (r2) are complete now.

## Not done
- Colour range and iso levels have no widgets in the page (set `range` and `levels` through the Scene); no clipping planes; no volume-rendering opacity curve editor.
- The Ortho view's planes are the Reconstruction's values, not the difference or overlay modes of the viewer.
- Cold start of the first 3D picture on the pod takes about 4 s.

## Revision, 2026-11-30: the page draws the 3D panels itself (WebGL2)
Use showed the server-drawn version was not good enough for turning the view: every angle was a render on the server and a PNG sent back (about 0.1-0.4 s of rendering plus the transfer, one picture in flight at a time), so dragging ran at a few frames per second and worse over a port-forward. The decision of ADR 0001 (3D on the server) was wrong for interaction and is reversed for the page:
- **Ortho view**: three small planes (`GET /oplane?recon&axis&index&maxside`, 16-bit over the pyramid's quantisation range, from the finest level of at most 512 voxels per side) are textured onto quads in WebGL2; the window, colormap and linked viewer's range are applied in the browser, so a colour change needs no request. The planes are refetched (debounced, latest wins) only when the linked viewer's cursor moves; the yellow window follows the viewer's zoom live.
- **Volume panel**: a small 8-bit copy of the volume (`GET /vol3d?recon&maxside&lo&hi`, 256 voxels per side by default: 2 MB for file_4 at level 3) is a 3D texture; a fragment shader ray-marches it (volume rendering with the colormap and the opacity ramp, or up to four shaded iso-surfaces). Turning the view is a redraw on the GPU of the browser: **no request at all** (checked in the browser test: no `/panel`, `/vol3d` or `/oplane` request during a drag), and during a drag the volume is drawn at half resolution. The camera is saved in the Scene when the drag ends, so the agent sees it.
- The server renderer (`render3d.py`) stays for the agent's `snapshot` and for browsers without WebGL2 (the page falls back to the PNG panel automatically). Both draw from the same parameters, so a snapshot matches what the person sees.
- Measured in headless Chromium with software WebGL (SwiftShader, the slowest case): 30 drag steps on the Volume panel of file_4 in 0.7 s, no requests. With a real GPU in the person's browser it is smooth.
- Costs: only a plane or a 2 MB volume crosses the network, once per change of what is shown; `max_side` raises the detail (a bigger level means a bigger one-off transfer).

## Follow-up, 2026-11-30 (use feedback)
- **Camera link group** (`link.camera`, default group `cam` for new Ortho and Volume panels): turn one 3D panel and the others in the group turn with it, live while dragging (client side) and saved in the Scene; a "view" menu in each bar leaves or changes the group. The server's `apply` and the page share the rule (`Scene._sync_ranges`).
- **Opacity**: the old law reached only 0.6 of an opacity per 1/50 of the volume's length at its densest value, so even 1.0 looked thin. Now the extinction is `sigma = 130 * opacity^2 * ramp / L` (L = the volume's longest side): the same look at 0.6 as before, and 1.0 is 2.8 times denser. The server's VTK path uses the same law.
- **Global slice cursor**: `global.cursor` [z, y, x] with header sliders z, y, x next to the projection slider. A viewer or Ortho view follows it when its **global** box is ticked (it is the cursor link group named `global`): moving the header sliders moves every follower live, moving a follower's own slider or crosshair moves the global one, unticking leaves the group (a viewer returns to `vol`). The first panel that joins lends its cursor if nothing is global yet. An Ortho view linked to a viewer (`viewer: pN`) follows that viewer.
- **Rotation-centre line** on the projection panel (dashed cyan, the committed centre) now has a `show_centre` parameter and a "centre" checkbox.
- **Lesson** (p12 report): the page now reports its JavaScript errors to `client_errors.log` in the workspace; the slice panel report could not be reproduced and the panel was removed by the user.
- **Ortho slider behaviour (2026-11-30)**: while a slice slider (the header's, a viewer's, another panel's) is being dragged, the Ortho view moves the coloured frames (and the yellow windows) at once but does not fetch planes; the pictures stay where they were fetched and a plane is requested only after the cursor has rested for 250 ms (`GL_SETTLE_MS`), one request per axis that changed, latest wins, then it jumps to the new position. A burst of 14 slider steps in 170 ms makes exactly one plane request (browser test).
