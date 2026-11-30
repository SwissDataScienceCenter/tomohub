# M3d findings: comparing two Reconstructions in the Slice viewer

2026-11-28. Why now: comparing reconstructions of one object (algorithms, centre, denoising, ...) is a core use of the viewer. The design had it (link groups for Cursor, zoom and colour range in DESIGN.md "Architecture"; Reconstructions "can be loaded and compared" and the Grid rule in CONTEXT.md; side-by-side comparison scheduled in M5), but M3b stored cursor and zoom per panel with no linking. Brought forward so that it is not retrofitted.

## What exists
- **Link groups of three kinds** on every viewer panel: `link: {cursor, zoom, range}`; panels in one group of one kind always hold the same value (change it in one and the others follow; a panel joining a group takes the group's value). The Scene does this in one place (`Scene._sync_ranges`, generalised), so the agent's `apply` and the page behave the same. A viewer joins group `vol` for all three by default, so two viewers of two Reconstructions move, zoom and share a colour range together; projections and sinograms keep their own `g0` range group. The browser also propagates the interaction live to the linked viewers (they follow while you drag; the Scene catches up when it is saved).
- **Difference viewer**: `display: "diff"` with `against: rK` shows Reconstruction minus `against`, tile by tile on the server (the difference of two pyramid levels, quantised over a symmetric range taken from a coarse level; the mean of a difference is the difference of the means, so every level is consistent). A difference viewer has no colour-range link by default and a symmetric range; the page's menu sets the diverging `coolwarm` colormap.
- **Grid rule**: both volumes must have the same shape (same rows, binning, detector width), else `grid_mismatch` with a hint; per-volume offsets and crops are still not implemented (so Reconstructions of different row ranges cannot be compared yet).
- **Page**: each viewer's bar has a Reconstruction menu (from the Status's list of finished Reconstructions, with centre and filter), `image / minus` and the `against` menu, the three group menus (cursor, zoom, range) and a **fit** button that returns all linked viewers to the full views. Panning is limited so the plane cannot be lost (the centre stays on the plane; zoom-out is limited to half the fit).
- **Numbers**: `analyze compare_recons {a, b}` gives RMS and mean difference, the maximum, the RMS relative to the first one's standard deviation, correlation, PSNR against the first one's range, the RMS per z slice, and the centre slice at full resolution. It is a difference between two Reconstructions, not an error against a truth.
- Snapshots of a difference viewer give the three difference planes stacked.

## file_4: the two centres, side by side
Same rows 22-278 and settings; r1 with centre 1009.2 (our estimate, committed), r2 with 1007.9 (the project calibration); r2 took 150 s on an A100 portion.
- `compare_recons`: correlation 0.555, RMS difference 0.00044 (0.94 of r1's own standard deviation): a 1.3 px centre shift changes the reconstruction a lot.
- Sharpness (normalised total variation of the smoothed slice, lower = sharper) on four z slices that were NOT used in the centre sweep (rows 42, 82, 222, 262): r1 0.03512, 0.03573, 0.03513, 0.03539; r2 0.03553, 0.03614, 0.03554, 0.03580: **r1 is sharper on all four, by about 1.2 percent**.
- Linked side by side at 4x on the slab's edge, r1 shows a clean edge with a thin bright rim and r2 a doubled, softer edge. So the evidence favours 1009.2, which agrees with the mirror estimate and the beamline log; the calibration value is not supported. (A visual and a TV check, not a proof; the user can judge in the viewer.)

## Not done
- Offsets and crops to compare volumes on different Grids; Reconstructions of different binning.
- Blink / curtain / checkerboard overlays in one panel (two linked panels and the difference viewer cover the common cases); a per-slice error plot panel (the numbers exist in `compare_recons`).
- Linking the Slice viewer to Projection panels (the projection index).
