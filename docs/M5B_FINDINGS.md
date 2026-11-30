# M5b findings: comparison extras

2026-11-29. Plan: [M5_PLAN.md](M5_PLAN.md).

## What exists
- **Overlays in the Slice viewer**: `display: curtain | blink | checker` (next to `a` and `diff`), with `against` on the same Grid. Drawn in the browser from the tiles of both Volumes (each with its own 16-bit quantisation range, one shared colour range and colormap), so scrubbing, zoom and the colour range stay instant. Curtain: `against` right of a draggable divider (drag it in any plane; saved as `split` 0..1, visible to the agent), labels on both sides; blink: the two alternate every 0.7 s (the hidden one still fetches its tiles, so blinking never waits); checker: squares of `cell` screen pixels. `vmeta` returns `against_pyramid` and the levels both Volumes have. Snapshots of an overlay viewer show the curtain at `split` (a still picture cannot blink) or the checkerboard. Grid mismatch and a missing `against` give structured errors.
- **`slice_error` panel** (`a`, `b`, `metric` rms | relative | correlation, `viewer`): the per-axial-slice difference of two Reconstructions (pyramid level 1 when both have it, so half the slices). With `viewer: "p17"` it takes the pair from that viewer when it compares two, draws a dashed line at the viewer's z Cursor that follows live while the viewer is dragged or its slider moved (client overlay, no reload), and a click on the curve sets the z of that viewer's cursor (every viewer in its cursor group follows). `describe` gives min, max, mean and the worst slices.
- **Ring correlation with the translation removed**: `align: true` on the spectrum panel and in `analyze("spectrum")`. The in-plane shift between each Reconstruction and the reference is estimated by phase correlation on the low frequencies (sub-voxel, parabola through the peak), reported as `shift_yx_voxels`, and undone in the Fourier domain before the ring correlation. Checked on a Fourier-shifted image: the estimate lands within 0.1 voxel of the true (1.3, -2.6) and the high rings go from below 0.5 to above 0.97.

## file_4, r1 (centre 1009.2) vs r2 (1007.9), 12 axial slices
- Estimated shift (dy, dx) = (1.67, -0.00) voxels: purely along y, and larger than the 1.3 px difference of the two centres. A centre error is not an exact translation (the low-frequency estimate is also weighted by where the object has structure), so read the number as a diagnostic, not as a measurement of the centre.
- Ring correlation, band means (0-0.1, 0.1-0.25, 0.25-0.4, 0.4-0.5 cycles/voxel): unaligned 0.89, 0.13, -0.83, -0.85; **aligned 0.985, 0.86, 0.60, 0.35**. It falls below 0.5 at 0.374 cycles/voxel instead of 0.128. After the shift is taken out the two centres agree well up to about a third of Nyquist; what remains at high frequencies is the noise (the power spectra are equal) plus whatever a wrong centre does besides shifting.
- Per-slice RMS difference r1 - r2 is flat across the 256 slices (about 4.4e-4), no slice is special: the centre difference acts the same on every row.

## Not done
- **Different Grids** (offsets and crops so that Reconstructions of different row ranges can be compared): not built. The pyramid levels would need a per-volume z offset that is not a multiple of 2^level, which makes the coarse tiles of a difference or overlay slightly wrong; the clean way is to require equal in-plane shape and align z at level 0 only. Needs a decision before building.
- Slice viewer linked to the projection index (a projection panel follows the viewer's z, or the reverse): not built.
- The slice-error panel computes on level 1 (half the slices); an exact level-0 option costs a full read of both Volumes.
- The browser tests of this milestone take two minutes (they read canvas pixels); they pass.
