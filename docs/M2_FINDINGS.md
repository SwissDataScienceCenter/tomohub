# M2 findings: rotation centre

2026-11-28. Plan: [DESIGN.md](DESIGN.md) ("Reconstruction"). Convention and vocabulary: [CONTEXT.md](../CONTEXT.md) (Rotation centre, Centre panel).

## What exists

- `recon.py`: parallel-beam FBP of detector rows with two backends behind one call (`fbp_rows`): a **numpy reference** (FFT ramp filter with Ram-Lak / Shepp-Logan / cosine / Hamming / Hann windows, pixel-driven back-projection, threaded over views; exact on a uniform disk) and **astra_torch** on a GPU pod (`astra_available()` picks it). Also `destripe`, cosine-tapered `pad_sinogram` (pad_factor 2.0 = the project standard), band-limited sub-pixel `shift_columns`, and the sharpness scores.
- `centre.py`: three methods, all proposals (nothing is written until `scan_edit`):
  - **mirror**: opposite-pair registration. Pairs about 180 degrees apart (angles may cover 180 or 360 degrees; selected projections only), per-row cross-correlation of the high-passed first projection with the flipped second; per-row estimates, spread, number of pairs, straight-line fit of centre against row (the axis tilt).
  - **sweep**: one row reconstructed at many candidate columns, scored by the (minus) normalised total variation of the smoothed slice; coarse pass, then 9 finer candidates around the peak and a least-squares parabola. Flags a peak at the edge of the range.
  - **com**: centre of mass of the mean attenuation profile (sanity check only).
- Hub/MCP: `analyze rotation_centre` (`params`: method, row, from_col, to_col, step, filter, pad_factor, metric, bin, max_views, destripe, rows, refine). A sweep runs as a background job and is cached in the Workspace; the first call returns `computing`, a repeat call (or a Centre panel with the same parameters) returns the result. `scan_edit {"rotation_centre": {column, tilt_deg?, method?, evidence?}}` is validated (column inside the detector, tilt within 10 degrees).
- **Centre panel** (`method` sweep or mirror): score curve above a mosaic of slices at several candidates (best in green, committed centre dashed), or the per-row estimates with the tilt fit. A committed centre is a dashed line on every Projection panel.
- Page: layout, ranges, and the new panel work as before; stale-tile range display fixed (a manual range always shows the state's values).

## Verification

- Analytic phantom (uniform disks, exact line integrals, known axis, optional tilt): mirror within 0.35 px on 180 degree scans (one pair), 0.2 px on 360 degree scans with 8 pairs; sweep within 0.1 px with the refinement pass; tilt slope recovered. 87 tests pass here (CPU), plus 2 `gpu` tests on a pod.
- **GPU backend** (RunAI A100 portion): astra_torch's slice is the numpy reference turned by 90 degrees (correlation 1.000 after one `np.rot90`; before the fix 0.08, as M0 had warned). `fbp_rows_astra` now rotates it back; the GPU tests (`tests/test_gpu_backend.py`: correlation > 0.98, amplitude within 5 %, same sweep result as numpy) pass. The sweep's sharpness is rotation invariant, so earlier GPU centre values were not affected.

## file_4 (real data, row 150 unless stated)

| method | result | time |
|---|---|---|
| mirror, 5 rows, 3 opposite pairs | 1009.26 (rows 1009.23 to 1009.30, spread 0.06 px, tilt 0.007 degrees) | 1.7 s CPU |
| sweep, GPU, bin 1 | 1009.20 | 7.0 s (21 reconstructions) |
| sweep, GPU, bin 2 | 1009.19 | 2.0 s |
| sweep, GPU, bin 4 | 1008.90 | 1.5 s |
| sweep, numpy, bin 4 | 1009.40 (1009.42 on a finer grid) | 94 s CPU for 21 (3.3 s per) |
| centre of mass | 1007.77 | 0.2 s |

- The three sound estimates (mirror, GPU bin 1 and 2) agree to 0.07 px. **Binning biases the peak by up to about 0.5 px** and in different directions per backend: use bin 1 or 2 for the final number. The automatic bin is now the finest affordable (up to 2048 columns on a GPU, 512 on the CPU reference).
- **Open question for the user**: the project's calibration for file_4 (`file_4_extracted_rowband_calibration.npz`) says centre 1007.9 (`center_shift` -0.4); the beamline log lists "Original rotation center" values of 1009.0 to 1009.9; our independent methods say about 1009.2. The calibration is about 1.3 px away from the three estimates here, and I did not check how it was derived. The centre of mass (1007.77) is not an estimate for this object (it does not fill the field of view).
- The raw gradient energy ("tenengrad") of the noisy slice is flat (0.0195 across 13 candidates); total variation of the smoothed slice has a clear single minimum. The default is `tv`.

## Decisions and traps

- **Destriping before the sweep is off by default.** On a narrow object the view average still contains the object and the destripe subtracts part of it; on the 128-column phantom this shifted the peak by 0.45 px. Rings barely move the centre.
- A centre is a detector column counted from the centre of the first pixel (image centre (C - 1) / 2), as in the calibration files (`center_shift = (W - 1) / 2 - center`).
- Mirror needs opposite projections and a parallel geometry; it raises `no_opposite_pairs` / `not_supported` with a hint. Laminography centres are not implemented. The mirror estimate also fails when the object is wider than the field of view (known from file_9: 4 px off); the sweep is the check.
- Candidate range when not given: 8 px around the committed centre, else around the mirror estimate, else around the image centre; at most 201 candidates.
- The sweep reads one row of every (strided) selected projection (up to `max_views`, default 500): file_4 1.3 s, file_1 about 10 s.

## Not done

- Centre per row from the sweep (tilt from sweeps rather than from mirror estimates); the centre of mass as an Operation (it is a built-in method instead).
- Applying the centre: it is stored and shown; the reconstruction recipe that uses it is M3.
- Laminography centres, Paganin and other corrections.
- A sweep over many rows in one go, and a click on the score curve that proposes a centre.
