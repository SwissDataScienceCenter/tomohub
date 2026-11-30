# M3a findings: reconstruction jobs and a simple slice panel

2026-11-28. Plan: [M3_PLAN.md](M3_PLAN.md).

## What exists
- `recipe.py`: the Recipe (filter, pad_factor, destripe kernel, rows, bin, centre, dtype, backend, block_gb), validated; `resolve` fills in the Scan's committed Rotation centre (error `no_rotation_centre` with a hint if there is none), the explicit projection list (the Selection) and angle range; `estimate` states the volume size and, for the numpy reference, the CPU seconds before launching. A CPU job estimated above 10 minutes is refused unless `force_cpu`.
- `worker.py` (`python -m tomohub.worker <dir>`): separate process; reads row blocks sized by a memory budget, bins counts, corrects to attenuation, destripes (kernel 31), padded FBP (GPU `astra_torch` on a pod, numpy reference otherwise), writes `volume.npy` block by block with `status.json`; resumable, cancellable (a `cancel` file is checked between blocks; the viewer terminates the process after 5 s).
- `recons.py` + Hub: `recons/<id>/{recipe.json, scan.json (the Scan as it was), status.json, meta.json, volume.npy, worker.log}`; ids r1, r2, ... never reused; a restarted viewer finds them and marks workers that disappeared `interrupted`. MCP `run_job(kind="reconstruct", params)` (incl. `dry_run`, `force_cpu`, `resume`) and `jobs(list|poll|cancel)`; the Status lists running jobs with rows done.
- `slice` panel: axis z/y/x, index, colour range (shares range groups; not in `g0` by default because its values are not comparable with projections), colormap, recon id; drawn on the server. The page has axis and index controls.

## Verification
- Phantom with exact attenuation: the reconstruction gives 0.0200 / 0.080 / 0.060 for the three disks within the test tolerance and about 0 outside; a recipe centre overrides the Scan's and is stored; binning halves the volume and doubles the per-voxel value; cancel then resume equals an uninterrupted job; a dying worker (CUDA missing) is reported as failed with the log tail; bad recipes get structured errors. MCP end to end included. 95 tests pass here.
- **file_4 on a GPU pod** (A100 portion): rows 22..278 (the compression-paper band), 1001 views, centre 1009.2, Ram-Lak, pad 2.0, destripe 31: volume 256 x 2016 x 2016 float32 (4.2 GB) in **147 s** including reading 1.2 GB of projections; recon `r1` in `/mydata/sdate/shared/tomohub/workspaces/file4/recons/r1`. The slice shows a sharp circular container with a slab and no doubled edges or cupping; attenuation per pixel 0.001 to 0.003. (No ground truth: this is a look, not a validation against the calibration centre 1007.9.)

## Not done (M3b/c)
- Pyramid, client-drawn tiles, the three-Orthoslice Slice viewer with a linked crosshair, level-of-detail scrubbing; the per-axis local cache. The current slice panel reads a plane of the memory-mapped volume (z is fast; y and x planes read across the whole file) and draws a PNG, so scrubbing is slow on big volumes.
- Iterative algorithms, laminography, Paganin; tilt correction.
