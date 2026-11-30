# M1: Scan, projection analysis, MCP

Goal: a person and the agent can open a Scan, look at Projections in the three Display modes, find problems (frame statistics, sinogram, hot-pixel candidates), and record what they decide (Selection, Detector mask) in `scan.json`. Both through the same Scene.

## M1a: headless core (done 2026-11-27, 24 unit tests + 3 real-data smoke tests, 3 s and 28 s)

| Module (`src/tomohub/`) | What it does |
|---|---|
| `errors.py` | `TomoHubError(code, message, path, hint)`: every error says what would work |
| `scan.py` | `Scan` over a Reader (`tiff_folder`, `hdf5`; registry `READERS` for agent-written ones): dark and flat means, leading/trailing/mean flat, `flat_report()`, `image(i, mode)`, `read_many`, `summary()`; `propose_tiff_folder()` proposes a `scan.json` from a beamline `.log` and lists its evidence |
| `display.py` | Display modes `counts`, `corrected`, `attenuation` (floors as the project's `attenuation()`) |
| `selection.py` | Selection expressions (`keep`/`drop` clauses with `indices`, `range`, `parity`, `every`, `angle_window`), resolved list, compact `describe` |
| `detmask.py` | Detector mask (pixels and regions), median fill, `hot_pixel_candidates` (proposes only) |
| `stats.py` | `frame_stats` (cached in the Workspace), `outlier_frames`, `sinogram`, `median_projection`, `hot_pixels` |
| `workspace.py` | `Workspace`: `scan.json` written atomically, cache folder; default root `/mydata/sdate/shared/tomohub/workspaces` |
| `synthetic.py` | Synthetic TIFF scan with known attenuation, two bad frames, two hot pixels |

Real data (file_4, 300x2016, 1001 projections): the proposal reproduces the documented layout; trailing flats are bit-identical to the leading ones (the open question of DATA_REPORT section 6, now answered by `flat_report()`); frame statistics for all projections take 4 s warm and 12 s cold; a sinogram row 3.7 s.

## M1b: Scene, MCP, UI (next)

1. **Done 2026-11-27 (9 tests):** `scene.py` copied from tt_viewer and adapted: merge-patch, specs, history 20, atomic save, `new:` panel keys; panel types `projection`, `sinogram`, `frame_stats`, `plot`; global state `projection` (current index) and `mode`.
2. `mcp_server.py`: `status`, `list_data`, `apply`, `snapshot`, `probe`, `describe`, `undo`, `history`, `reload_sources`; `scan_*` actions through `apply` on `sources.scan` (propose, confirm, Selection, Detector mask).
3. Server-side rendering of a panel as PNG (matplotlib, copied `plots.py`) for Snapshots.
4. Browser: Projection panel as a canvas that receives windowed tiles, window and colormap applied client side; the projection slider with ack-gated, latest-wins requests (M0 rule); sinogram and frame-statistics panels from the same renderer; click on frame statistics sets the current projection.
5. Tests: unit (Scene), end to end over MCP with a restart, headless browser (including a slow-disk case), UI-wiring guard.
6. Findings: `M1_FINDINGS.md`, including timings on file_1 (18.9 GB, 2160x2560x1501) in the pod.
