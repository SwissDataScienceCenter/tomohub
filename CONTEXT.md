# TomoHub

The place where a scientist, helped by an AI agent, looks at the data of a tomography experiment, finds and fixes problems in the measured projections, runs reconstructions on a GPU node, and checks the reconstructions against the measurements. A person and an agent explore and change the same state, each able to see it. Absorption or phase-contrast CT and parallel-beam laminography; cone beam later. Sibling of the tensor-tomography viewer `tt_viewer`, standalone.

Work goes in two stages: first problems in the Projections (bad Projections, rotation centre, corrections), then problems in the Reconstructions.

## Language

### Measured data

**Scan**:
One acquisition: its Projections, dark and flat frames, the rotation angle of each Projection, the Geometry, and the metadata the acquisition recorded. Stands alone: it need not come from any particular project.
_Avoid_: dataset, experiment, acquisition (as a noun for the data)

**Projection**:
One measured 2D detector image at one rotation angle. A set of Projections over angles is the input of a Reconstruction.
_Avoid_: frame, view, radiograph. (A maximum-intensity projection of a Volume is a **MIP**, never a Projection.)

**Display mode**:
How a Projection is shown: as raw counts, dark/flat corrected, or as attenuation. A Display mode changes only what is drawn, never the data.
_Avoid_: normalisation (that is one of the modes' steps, not the choice)

**Sinogram**:
One detector row of all Projections, shown as angle against detector column.

**Geometry**:
How Projections relate to the sample: parallel-beam CT, or parallel-beam laminography with its laminography angle. Includes pixel size and the rotation centre.
_Avoid_: setup, configuration

**Rotation centre**:
The detector column (and its variation with row, if the axis is tilted) onto which the rotation axis projects. Counted from the centre of the first pixel, so the image centre of a C-column detector is (C - 1) / 2; may be fractional. Estimated by a method, with the method and result recorded (stored in the Scan as `rotation_centre: {column, tilt_deg?, method?, evidence?}`, committed only by a person or the agent).
_Avoid_: COR as the only name (it is the accepted abbreviation), centre of the image

**Selection**:
The subset of a Scan's Projections that a Recipe uses, written as an expression (indices, ranges, stride, parity, an angle window, or "all except …") and stored together with the explicit list it resolved to. Chosen by the user or the agent; nothing is ever selected out automatically. Odd and even Selections give two Reconstructions that differ in nothing else.
_Avoid_: subset, filter

**Excluded projection**:
A Projection that the user or agent has taken out of the Selection, with a recorded reason (beam drop, outlier, shifted, …). The data is never altered or deleted.
_Avoid_: bad frame, removed projection

**Detector mask**:
Pixels and regions of the detector (hot pixels, dead areas) that the user or agent marks as unreliable. Masked pixels are filled from their good neighbours before the attenuation is computed.
_Avoid_: bad-pixel map, weight map

### Volumes

**Volume**:
Any 3D scalar array on a regular grid: a Reconstruction, a Derived volume, a mask, a Fourier volume.
_Avoid_: tomogram, stack

**Reconstruction**:
A Volume computed from a Scan's Projections by a named algorithm, carrying the Recipe that produced it. Several Reconstructions of the same Scan (different algorithms, centres, exclusions) can be loaded and compared.
_Avoid_: recon, result

**Recipe**:
The complete, saved list of choices that turns a Scan into a Reconstruction: which Projections, the Rotation centre, the corrections, the algorithm and its settings, the region reconstructed. Stored with the Reconstruction as its provenance.
_Avoid_: pipeline, config, parameters

**Reconstruction job**:
A running or finished execution of a Recipe on the GPU node. While any background job runs (a reconstruction, re-projection, Fourier volume, movie, or the preparation of a finished Volume: its zoom levels and this node's x-ordered copy) the page shows a chip with a progress bar at the right of the brand bar, and a popover with a bar and a cancel button per job; a finished job stays listed for a few seconds, with its error if it failed. The Status lists the same jobs with `key`, `label`, `done`, `total`.

**Re-projection**:
The forward projection of a Reconstruction at the Scan's angles, to be compared with the measured Projections.
_Avoid_: reprojection error (that is the comparison, see Residual)

**Residual**:
Measured Projection minus Re-projection, in a stated domain (attenuation by default). Its per-angle mean-square value is the **projection error**. Neither is a held-out metric for a Projection the Recipe used (the reconstruction was fitted to it): a small residual says the volume explains the data, not that it is right. Projections the Recipe did not use (Excluded or left out of the Selection) are held out, and are reported separately. For a 360 degree Scan the projection error also tests the Rotation centre; for 180 degrees it is a weak test.

**Derived volume**:
A Volume computed from other Volumes (or Projections) by an Operation, rather than read from a file. It can be baked to a file.
_Avoid_: computed volume, virtual volume

**Operation**:
A named function that takes Volumes or Projections as input and yields a Volume, a number or plot data. Either predefined (difference, ratio, smoothing, …) or supplied as code by the agent.
_Avoid_: filter, script, plugin

**Grid**:
The voxel lattice of a Volume. Volumes can be compared or linked only when their Grids coincide after each Volume's declared offset and crop.

**Orthoslices**:
The three mutually orthogonal planes (xy, xz, yz) through the Cursor.
_Avoid_: axial slices (in CT, "axial" means the xy plane only)

**Reader**:
The small adapter that opens one on-disk format as a Volume or a set of Projections. A few formats are built in; for any other format the agent writes a Reader on request.
_Avoid_: loader, importer, plugin

### Workspace

**Workspace**:
The writable folder of one Scan's work: its analysis state (Rotation centre, Excluded projections, Recipes), its Reconstructions, job logs and Scene. The measured data itself is never written to.
_Avoid_: project (too vague), session

**Reconstruction-only Workspace**:
A Workspace whose Scan has no projections (`source.kind: none`, 0 projections, no angles): volumes are imported into it (`import_volume`: .npy, HDF5, TIFF stack or folder) as Volumes of kind `imported` (ids r<k>, like Reconstructions) for algorithms whose input is a reconstruction. Everything that reads a volume works (Slice viewer, Ortho, Volume 3D, spectrum, per-slice difference, comparisons, Fourier volumes, slice and turntable movies); everything that needs the measured data answers `no_projections` (projection, sinogram, statistics, centre and re-projection panels; reconstruct, reproject, the rotation centre). An imported volume can also join a Workspace that has a Scan, for comparison; it is then not a Reconstruction of that Scan, so it cannot be re-projected.
_Avoid_: volume workspace, projection-free

**Scene**:
The complete, serializable arrangement the user and agent share: the loaded Volumes and Projections, the Panels, the link groups and the Cursor.
_Avoid_: session, layout

**Panel**:
One viewport of a given type showing one Volume, Projection set, Operation result or plot. Added, removed and retyped freely by user or agent.
_Avoid_: view, window, widget

**Cursor**:
The selected voxel (x, y, z) of a Grid. Shared by every Panel in the same link group.

**Link group**:
A named set of Panels that share one aspect of their state (Cursor, zoom and pan, colour range or camera). Each aspect is linked separately.

**Snapshot**:
An image of one Panel at a requested resolution, returned with that Panel's JSON state.
_Avoid_: screenshot

**Status**:
The description of the Scene and running jobs that the agent receives with every response: arrangement and each Panel's JSON state, no images.

### Panel types

**Projection panel**:
Shows one Projection of the current projection index in a chosen Display mode, or its Residual.

**Sinogram panel**:
Shows one detector row across all Projections, with Excluded projections marked.

**Frame-statistics panel**:
Quantiles of Projection intensity against angle index, for spotting outliers; clicking a Projection excludes or restores it.

**Centre panel**:
Shows the result of a Rotation-centre method: for the sweep, the sharpness curve over the candidate centres above a mosaic of one row reconstructed at some of them; for the mirror method, the per-row opposite-projection estimates with the tilt fit. The committed centre is drawn as a dashed line on every Projection panel.

**Projection-error panel**:
Shows the projection error of a Reconstruction (and optionally a second one, dashed) per Projection, per detector row or per detector column, with the Projections the Recipe did not use marked; or, for one Projection, the measured picture, the Re-projection and the Residual. Reads the result of a `reproject` job stored with the Reconstruction (`reproj/`: residual and re-projection as float16, statistics as JSON).

**Slice viewer**:
One Panel with the three Orthoslices of one Volume, each with its own zoom and pan, sharing one colour range, with a draggable crosshair that sets the Cursor.

**Pyramid**:
The levels of a Volume at 1/2, 1/4, ... resolution (every axis halved by averaging, down to one 256-voxel tile), stored next to the Volume and built by a worker. The Slice viewer draws from the finest level that is at most one screen pixel per voxel, so zooming out shows averaged data and zooming in real voxels. Tiles are 256 x 256, sent as 16-bit values over a per-volume range and windowed in the browser.
_Avoid_: mipmap, thumbnails

**Ortho view**:
A 3D Panel showing the three Orthoslices as planes in space, with a window on each plane marking the part currently visible in the Slice viewer. Not meant to show every voxel at once. In the page each plane is a whole-plane picture of at most `max_side` voxels, and where the view is zoomed the part on screen is read again from a finer pyramid level once the view rests; snapshots and movies draw the `max_side` level only.

**Volume panel**:
A 3D Panel that renders a Volume as a volume rendering or as iso-contours. In the page, where it is zoomed, a finer block of about 256^3 voxels placed on what is seen in the middle of the view is rendered inside the coarse volume; snapshots and movies draw the coarse volume only.

**Fourier panel**:
A Slice viewer, Ortho view or Volume panel showing the Fourier transform of a Volume. Its Cursor is in frequency coordinates.

**Fourier volume**:
The centred 3D Fourier transform of a Reconstruction (Hann-windowed; log10 amplitude by default), stored as a Volume `f<k>` with its own pyramid; zero frequency at index n // 2. Made by a `fourier` job; not a Reconstruction of the Scan (no Recipe, no Re-projection, never "the newest Reconstruction").

**Overlay (curtain, blink, checker)**:
Display modes of a Slice viewer that put two Reconstructions of one Grid in one picture, drawn in the browser from both Volumes' tiles with the same colour range: a curtain (a left of a draggable divider, the other right of it), blink (the two alternate), a checkerboard. The divider position is saved with the panel (`split`). The Ortho view and the Volume panel have the curtain too (`display: curtain`, `against`, `split`): one camera and one colour range, the divider vertical on the screen; dragging it moves the divider, dragging elsewhere turns the view.

**Slice-error panel**:
Plots a per-axial-slice measure of the difference of two Reconstructions (RMS, relative RMS, correlation) against the slice number. Linked to a Slice viewer: its dashed line is the viewer's z Cursor, and a click on the curve moves that Cursor (and every viewer in its cursor group).

**Movie**:
A sequence of frames of one or more panels (side by side) rendered while one thing sweeps: the current projection, a Cursor axis (a slice sweep) or the camera of a 3D panel (a turntable). Made by a `movie` job in its own process from a private copy of the Scene, written as H.264 (or an animated GIF without ffmpeg) into the Workspace (`movies/m<k>/`), shown by a Movie panel.

**Global cursor**:
The slice Cursor in the Scene's global state, with sliders in the page header next to the projection slider. A Slice viewer or Ortho view whose cursor link group is `global` (the default) follows it, and moving such a panel's own Cursor moves it.

**Spectrum panel**:
Shows, for several Reconstructions on one Grid, the azimuthally averaged power spectrum of their axial slices, or the Fourier ring correlation of each with a reference, against spatial frequency (cycles per voxel). An agreement between Reconstructions of one Scan, not a resolution against a truth.

**Plot panel**:
Draws a 2D plot of data supplied by the user or the agent.
