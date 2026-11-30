# M4 findings: re-projection and the projection error

2026-11-29. Plan: [DESIGN.md](DESIGN.md) ("Re-projection error"). Vocabulary: [CONTEXT.md](../CONTEXT.md) (Re-projection, Residual, Projection-error panel).

## What exists

- `recon.forward_rows`: parallel-beam forward projector, two backends. **numpy** reference (pixel-driven, each pixel split between its two nearest detector bins: the exact adjoint of `backproject`; unit pixel and detector spacing, so a uniform disk gives `2 mu sqrt(r^2 - t^2)`). **astra_torch** on the GPU (`FP3D_CUDA`, the geometry astra_torch's FBP uses; the volume is turned back to astra_torch's orientation, the detector is widened for the shifted axis and cropped afterwards).
- `reproject.py` and `run_job("reproject", {recon, views: all|used, store_fit, backend, block_gb, dry_run, resume, force, force_cpu})`: a worker process (`python -m tomohub.reproject <recon dir>`), blocks of detector rows, resumable and cancellable, results next to the Reconstruction in `recons/<id>/reproj/`:
  - `residual.npy` float16 (V, R, C): measured attenuation minus re-projection, for **every** projection of the Scan (default `views: all`), at the Reconstruction's rows and binning. "Measured" is what the reconstruction saw: Detector mask filled, binned, destriped if the Recipe destriped.
  - `fit.npy` float16: the re-projection (measured = fit + residual).
  - `stats.json`: per projection / per row / per column RMS and mean, the least-squares gain, overall / used / not-used blocks, and **the same RMS with each projection's own mean removed** ("without offset").
- Projections the Recipe did not use (not selected) are re-projected too and reported as `not_used`: they are the only held-out figures. The result carries a caveat text saying the rest is not held out.
- `reproj` panel (add menu: "projection error"): `show` = views (per projection, red lines = not used, dashed marker follows the projection slider, click sets the projection), rows, columns, or image (measured / re-projection / residual of one projection, following the current projection). `against` draws a second Reconstruction dashed. Automatic panel label.
- MCP: `run_job(reproject, ...)` (with `dry_run` for size and CPU-time estimate), `jobs(poll|cancel, id='reproj:r1')`, `analyze('reprojection', {recon, against, top})` (overall / used / not used, worst projections and rows, ratio of two Reconstructions), `describe` of the panel, and each Reconstruction in the Status carries a `reprojection` summary.
- Tests: `tests/test_reproject.py` (12: analytic disk and axis position, closed loop on a phantom, wrong-axis detection on 360 degrees, unused views, panel modes, click, refusals, dry run, resume/cancel, dead worker, browser) and a `gpu` test of the ASTRA projector. Full suite: 124 passed, 1 skipped (CPU); GPU tests 3 passed on the pod.

## Verification

- Phantom (uniform disks inside the field of view, exact line integrals): FBP then re-projection leaves 1.0 % of the signal, gain 1.000 (the FBP amplitude calibration is right for 180 and 360 degrees). A centre 1.3 px off raises the residual 6x on a 360 degree scan (0.011 to 0.069 of the signal) but only 1.9x on 180 degrees (0.010 to 0.020).
- GPU: ASTRA forward projector against the numpy reference, correlation > 0.995 for 180 and 360 degrees; the whole GPU chain (ASTRA FBP then ASTRA forward) leaves < 5 % of the signal.

## file_4 (rows 22-278, 1001 projections over 180 degrees, A100 portion)

| | r1 (centre 1009.2) | r2 (centre 1007.9) |
|---|---|---|
| time | 747 s | 718 s |
| RMS of residual | 0.1096 (10.4 % of signal) | 0.1093 (10.4 %) |
| mean of residual ("offset") | +0.1045 | +0.1042 |
| RMS without the offset | 0.0323 (3.1 %) | 0.0323 (3.1 %) |

- **The projection error does not tell the two centres apart here** (ratio 1.003). That is the limitation named in advance: file_4 covers 180 degrees, so a volume shifted by 1.3 px re-projects almost as well as the right one. The sharpness evidence (mirror, sweep, the side-by-side viewer) stays the argument for 1009.2; re-projection adds nothing for it. It would for a 360 degree scan.
- **Most of the residual is a constant offset per projection**, +0.064 to +0.144 depending on the projection (mean +0.105). A filtered back-projection cannot make a per-projection offset (the ramp filter removes it), so it shows up in full. In the residual picture of one projection the offset is not uniform: it is a smooth horizontal banding (it depends on the detector row and hardly on the column) on top of the constant. Likely a flat field that does not match the exposure (beam decay, background) or a background outside the reconstructed band; **not investigated**. It is why the panel header and the curves show the RMS with and without the offset, and why the least-squares gain (1.10) is not meaningful when an offset is present.
- Rows and columns: the residual is flat across rows (0.109-0.113) and roughly flat across columns (edges 0.12, middle 0.115).
- Worst projections are single frames (index 0, 336-342 around 60 degrees); look at them with the `image` mode before deciding anything. Nothing was excluded.

## Decisions and traps

- The residual compares against the data as the reconstruction saw it (destriped if the Recipe destriped). A comparison with the undestriped data is not offered yet.
- The volume covers only part of the object when the scan is an interior one; the projection of the cropped volume then lacks the outside mass, which raises the error near the detector edges (visible in the per-column curve). A volume wider than the detector (widened FBP) is not implemented.
- A re-projection of a 4 GB volume with 1001 views writes 2 GB (float16 residual and fit) next to it; `store_fit: false` halves it, at the cost of the measured and re-projected pictures.
- The numpy reference costs about 4e-9 s per voxel and view; jobs above 600 s are refused unless `force_cpu`.
- Launching: pod script `spike/pod_m4.sh` (GPU tests, then file_4 r1 and r2). The results are in the file4 Workspace (`recons/r1/reproj`, `r2/reproj`).

## Not done

- A sinogram-domain or recon-domain Residual panel that follows a row (the `image` mode shows one projection); a per-slice error plot linked to the viewer.
- Comparison against the undestriped data; centred (offset-free) re-projection as an option inside the volume.
- Laminography re-projection (the forward projector is parallel-beam CT only).
