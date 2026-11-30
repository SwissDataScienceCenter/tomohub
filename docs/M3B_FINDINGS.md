# M3b/c findings: pyramid, Slice viewer, per-axis cache

2026-11-28. Plan: [M3_PLAN.md](M3_PLAN.md).

## What exists
- `pyramid.py`: levels of a Volume (`pyramid/L<k>.npy`, float32), each level halving all three axes by averaging (an odd axis repeats its last voxel), until the largest axis is at most one 256-voxel tile (file_4: 256 x 2016 x 2016 gives 4 levels, the last 32 x 252 x 252). `pyramid.json` records the levels and the 16-bit quantisation range of the tiles. Built by a worker process (`python -m tomohub.worker pyramid <dir>`; also at the end of a reconstruction job; the viewer starts it when a Reconstruction has none). file_4's pyramid took 30 s from the 4.2 GB volume on this machine.
- Tile endpoint `GET /vtile?recon&axis&index&level&tx&ty`: 256 x 256 (smaller at the edges) 16-bit little-endian values, quantised over the volume's range, with `X-W`/`X-H`; `GET /vmeta?recon=` gives the shape, levels, quantisation range and pyramid state. `level_not_ready` while a level is missing.
- **Slice viewer** (panel type `viewer`; params `recon`, `cursor` [z, y, x], `views` {z, y, x: [scale, cx, cy]}, `range`, `colormap`): the three Orthoslices drawn in the browser, each on its own canvas as tall as its plane needs at its width (a thin y or x plane is a thin strip). Wheel zooms about the pointer, drag pans, click moves the crosshair (the Cursor) and double-click fits; each plane has a slider for its own slice. The coarsest level is drawn first and the wanted level on top, so something is always visible; tiles are dequantised and windowed in the browser (a colour-range or colormap change needs no request); the tile queue is rebuilt every frame (stale requests dropped before they are sent, at most 6 in flight); a 600-tile LRU cache. Zoom, pan and crosshair are saved a moment after the interaction stops and are visible to the agent; the colour range joins range groups like the other panels.
- Agent: `snapshot` of a viewer panel is the three planes stacked (cursor in the title); `describe` gives the cursor, views, plane statistics and the pyramid state.
- **Per-axis local cache** (the M0 decision): for a big level 0 (at least 2^27 voxels) a transposed copy (x, z, y) is built on LOCAL disk (`TOMOHUB_CACHE_DIR`, default `/tmp/tomohub_cache`) by the pyramid worker after the pyramid is done; x tiles at level 0 are read from it, so they are contiguous. It is disposable and is rebuilt when missing. z planes are contiguous in C order and y planes are rows of contiguous runs, so only x needed a copy. file_4: 4.2 GB in about 13 s.

## Verification
- Pyramid levels equal exact block means; tiles equal the quantised plane (error at most one quantisation step) for z, y and x, including edge tiles; the x cache gives bit-identical tiles; the hub starts the builder process, reports `level_not_ready`, and `status()` works while a builder runs (it crashed on the builder's process key before the test existed).
- Headless browser: tiles arrive and are drawn, the planes have the right heights, a click sets the crosshair, wheel zoom stores a view, double-click clears it, the slider moves a plane's slice. 98 tests pass in the whole suite (see the run at the end of this milestone).
- file_4 `r1` (4.2 GB): the viewer shows the tube with the slab sharply in all three planes; warm tiles come back in 4 to 12 ms.

## Not measured
- Cold x tiles on a fresh C-order volume, with and without the cache (the 16 GB M0 stress volume is HDF5, not an .npy from the worker; a cold test needs a volume whose pages are not in the cache). From M0: one cold x voxel per 4 KB page, about 260 MB per tile, so seconds per tile cold without the cache.
- Scrubbing speed on the pod, and 2000 x 2000 x 1000 stress volumes.

## Not done
- Cursor and zoom linking between viewers (link groups beyond the colour range), the Ortho view and the Volume panel (M5), Fourier panels (M5).
- A viewer-side toolbar (reset, fit all planes, per-plane colour bars), a line profile, ROI statistics and a scale bar (the checklist from the grill session).
- The server-drawn `slice` panel still exists for simple use and for agents.
