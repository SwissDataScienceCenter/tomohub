# M5 plan: Fourier, comparison, 3D

DESIGN.md schedules "side-by-side comparison, Fourier, Ortho view, Volume panel" for M5. Side-by-side comparison (linked viewers, the difference viewer, `compare_recons`) was brought forward into M3d. What is left is split so that each part can be tried and the 3D part, which depends on a GL stack nobody has measured yet, does not hold up the rest:

**M5a: Fourier volumes and spectra** (this part is built first because it needs no 3D and answers the most frequent question when comparing Reconstructions: where in frequency do they differ).
- `run_job(kind="fourier", {recon, rows, crop, window, quantity, backend})` writes a *Fourier volume* `f<k>` next to the Reconstructions: the centred 3D FFT of a Hann-windowed Reconstruction, as log10 amplitude (or amplitude), computed from the half spectrum (rfftn) and the symmetry |F(-k)| = |F(k)|. Zero frequency is at index n // 2 of every axis. numpy/scipy on CPU (refused above 20 GB estimated, `force` overrides); torch on a GPU when the volume fits. It gets a pyramid like any Volume, so the Slice viewer and the difference viewer work on it unchanged.
- The Slice viewer shows the Cursor of a Fourier volume as frequency (index - zero, and cycles per voxel).
- `spectrum` panel and `analyze("spectrum")`: the azimuthally averaged power spectrum of the axial slices of several Reconstructions, and the Fourier ring correlation of each with a reference, per spatial frequency, with band summaries and the frequencies where the correlation falls below 0.5 and 0.143. Agreement between Reconstructions, not a resolution against a truth (a resolution needs independent halves).

**M5b: comparison extras** (curtain / blink / checkerboard in one viewer; the per-slice error plot linked to the viewer's z cursor; Reconstructions on different Grids by offset and crop; Slice viewer linked to the projection index).

**M5c: 3D** (Ortho view with the viewer's windows marked, Volume panel with volume rendering and iso-contours). ADR 0001 says server-side PyVista shown in the page; first measure whether an EGL context exists on the GPU pod (the open item of M0), then decide between PyVista and a client-drawn WebGL view of a downsampled Volume.

Each part writes its findings (M5A_FINDINGS.md, ...).
