# M1 findings

2026-11-27. Projection analysis and the agent contract, on the CPU sandbox and one CPU-only RunAI pod. 55 tests pass (unit 36, MCP end to end with restart 1, headless browser 3, hub 15). Plan: [M1_PLAN.md](M1_PLAN.md).

## What exists

- **Core** (`src/tomohub/`): Scan over Readers (TIFF folder, HDF5), Display modes, Selection expressions, Detector mask, statistics (frame statistics, outlier frames, sinogram, hot-pixel candidates), Workspace (`scan.json`, atomic writes). Details in M1_PLAN.md.
- **Scene** (`scene.py`, from tt_viewer): validated merge-patch, 20-deep undo, atomic save, `new:` panel keys, spec-generated agent instructions. Panel types `projection`, `sinogram`, `frame_stats`, `plot`; global `projection`, `mode`, `flat`.
- **Hub** (`hub.py`, no transport): Scan access, `open_scan` (proposes a `scan.json` with its evidence), `scan_edit` (validated first, logged in `scan.json`, previous version kept in the Workspace's `history/`), `analyze` (proposals only), renderers for Snapshots, `probe`, `describe`, background frame-statistics job, status.
- **MCP** (`mcp_server.py`, 12 tools): `status list_data open_scan scan_edit apply snapshot probe describe analyze reload_sources undo history`. Errors come back as the structured `{code, path, message, hint}`.
- **Browser** (`web.py`, `page.html`): header with the projection slider, Display mode, flat choice, add/remove panels, undo; projection panels are canvases fed 8-bit tiles with the colormap applied in the browser from a 256-entry LUT; sinogram and frame-statistics panels are server PNGs and a click on them sets the current projection. Serves also under the RunAI path prefix.
- **Decisions recorded**: Selection and Detector mask are written only by a person or the agent, never by a detector; Scan decisions live in the Workspace, the Scene holds the view only.

## Deviations from the design

- **No trame in M1.** The shell is plain aiohttp plus a JavaScript page. trame adds nothing for 2D panels; it returns with the 3D panels in M3 and M5 (ADR 0001 stays true for 3D).
- **Frame statistics and sinogram rows are server PNGs, not client-drawn.** Only the projection panel uses tiles in M1. A client-drawn sinogram is a later optimisation.

## Timings (pod, file_1: 1501 projections of 2160x2560, 16.6 GB of TIFF on `/myhome/data`)

| Step | Time |
|---|---|
| One projection, cold, attenuation | 0.29 s |
| Calibration frames (10 darks, 100 flats) | 3.0 s |
| Range estimate from 40 evenly spaced projections | 3.1 s |
| Projection snapshot 800x600 | 1.0 s |
| Sinogram row, every 10th projection (150 reads) | 9.4 s |
| Frame statistics, all 1501 projections (8 threads) | 67.7 s (about 245 MB/s) |
| `open_scan` proposal | **70 s: a bug, now fixed** |

The 70 s was `Scan.summary()` comparing the leading and trailing flats, which reads all 200 flat frames (2.2 GB). The summary now reports only whether flats exist; `analyze("flat_report")` does the comparison on request (0.07 s to open file_4 afterwards). Note the lesson: a status field must never trigger a data pass.

Reading is the cost: a projection is 11 MB, so a sinogram row costs a read of every projection (about 95 s for all 1501 on this link, 9.4 s at stride 10). `projection_stride` exists for this reason. A row cache (all rows of the first N projections, or a transposed copy built once in the background) is the real fix and belongs with the M3 cache work. These throughputs (245 MB/s) are higher than the M0 single-stream figure because the readers are parallel.

## Real-data observations (file_4, GigaFRoST 300x2016, 1001 projections)

- The log-based proposal reproduces the documented layout (10 darks, 100 flats, 1001 projections, 100 trailing flats).
- The trailing flats are bit-identical to the leading ones (`flat_report`), answering the open question in the compression-paper DATA_REPORT section 6.
- Frame statistics flag nothing in the mean (robust sigma 0.0006) but several projections in the 99th percentile (indices 682 to 966); not examined. The hot-pixel proposal returns 261 pixels, a cluster near row 194, column 1889 that looks like an image feature rather than hot pixels; this is why detectors only propose.

## Verified behaviours

- A bad patch changes nothing (Scene and `scan_edit`), with a code and a hint; failed `scan_edit`s write nothing.
- One tile request in flight per panel, the newest wins, reads run in their own pool: with a simulated 300 ms read, 25 slider events produced at most 8 tile requests and an unrelated request still answered in under 250 ms.
- The Scene and the Scan's analysis state (Selection, Detector mask, confirmation) survive a server restart.

## Not done / next

- **Authenticated external URL** was not tested: the timing pod had no external URL (it holds real data and I do not know your RunAI identity for `authusers=`). Needs your user name, then a short test.
- **The page was only checked in headless Chromium and on file_4**, not in your Safari. Please open it once (`tomohub serve`, or in a pod) and tell me what is awkward.
- Sinogram and frame-statistics panels re-render the whole PNG per change; the projection tile has no client-side zoom or pan yet (M3's slice viewer will have it, and can be reused).
- Hot-pixel, outlier and flat analyses exist only as MCP tools; no UI.
- HDF5 Reader untested on a real file. TIFF reading is serial per file; fine at these sizes.
- Still open from M0: GL renderer string (first 3D pod), the redefined open-to-first-image and per-axis cache (built in M3).
