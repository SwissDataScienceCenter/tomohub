# TomoHub demo: static hourglass, 500 us exposure

Presenter's notes, ten steps, based on the scripted rehearsal on the fresh viewer (2026-12-01, `run_demo_steps.py`). Claude drives TomoHub live from the conversation; you ask, it applies the panel.

Everything below is precomputed and cached on the shared disk. A request to "segment" or "compute" on a cached item appears instantly. Say so in the room if asked ("this was computed earlier").

**Vocabulary rule for this demo: "the denoiser" always means Laine + RECODE** (volume r11, masks r14, sizes r17). Laine alone is not shown; do not mention it unless asked.

## 0. Dataset in one breath
- Static sand hourglass (bottom part), 500 us exposure per frame, 4 mm Si filter. 2000 projections over 180 deg (-0.45 to 179.48 deg), detector 528 x 672, 2.75 um pixel.
- Reconstructed band: detector rows 272-528 (256 slices of 672 x 672). Views 0-3 are excluded (start-up transient, see step 2). Rotation centre 341.5.
- Very low dose: about 100 counts per pixel, so the raw data is very noisy. That is the reason for the denoising in steps 5-6.
- Denoiser: **Laine + RECODE** = a self-supervised blind-spot denoiser on the projections (Laine) plus a correction stage on top of it (RECODE). Trained on this same scan, with no held-out data.

## 1. Order of the demo, with what to say and what to expect

| # | You ask | Panel (id) | What the audience sees | Say |
|---|---|---|---|---|
| 1 | "Show me the projections" | projection (p1) | Projection 1000 of 2000, 89.6 deg, transmission view | 500 us, about 100 counts per pixel. Individual grains are barely visible. |
| 2 | "Plot the intensity against the angle" (first projections look off) | two half-width plots (p2, p3) | View 0 low (49 counts), view 1 high (111), views 2-3 slightly high, then flat at 102.6 +/- 0.3 | The camera was still settling. Views 0-3 are excluded in the scan, nothing else drifts over 180 deg. |
| 3 | "Show me the FBP reconstruction in the slice viewer" | slice viewer (p4, volume r9) | Noisy bead pack, three planes (z, y, x), cursor at z = 232 | Plain filtered back-projection, 256 slices. Noisy but the beads are there. Streaks in the corners are interior tomography (the object is wider than the field of view), not noise. |
| 4 | "Try a thresholding segmentation to find the grains" | mask viewer (p5, volume r12) | Salt-and-pepper mask, speckled grains | Otsu threshold 0.00104, about 52 % foreground. The noise makes grains fall apart. Precomputed. |
| 5 | "Let's try a denoiser" / "compare the FBP with the denoised reconstruction" | the FBP panel (p4) becomes a curtain FBP \| denoiser (r9 \| r11) | Noisy left, clean right | Drag the divider. Grains have smooth interiors and sharp outlines; small and hollow beads are visible; the y and x planes are clean too. Corner streaks stay (interior tomography). |
| 6 | "Threshold FBP versus the denoised reconstruction" | curtain in p5 (r12 \| r14) | Speckled left, solid grains right | Thresholds 0.00104 (FBP) and 0.00087 (denoiser); foreground 52 % vs 62 %. Still some holes and merged neighbours. |
| 7 | "Histogram of grain sizes on the full volume, and a mask coloured by size" | curtain (p8, r15 \| r17) and half-width histogram (p9) | Coloured grains; histogram with two groups (about 40 and 85-95 um) | Medians 64 um (FBP) and 61 um (denoiser); 51.6 k vs 62.2 k cross-sections. FBP streaks in the y/x planes = slice-to-slice instability. |
| 8 | "Show it in 3D" then "colour so I can see the sizes" | 3D (p10, r17) | Pack in viridis colours | The small grains are hidden behind the big ones in 3D. |
| 8b | "Add the orthoslices" and "side by side in two columns" | ortho (p11) next to p10 | Planes through the pack with all sizes visible | Camera and cursor are linked. Move the z slider toward 128 for a central cut. |
| 9 | "How many grains are there? Give me statistics" | half-width statistics plot (p12, next to the histogram) | 4,208 grains, histogram plus text | See numbers below. |
| 10 | "Create the flyover movie and show it in a panel" | movie job on the 3D view and the orthoslices (p10 + p11), then a full-width movie panel (p13) | A 10 s turntable: the 3D pack on the left and the orthoslices on the right turn together once around (360 deg, 25 deg elevation), looping | It is a turntable (the camera orbits the pack), not a path through it. 240 frames at 24 fps, 1280 x 480, rendered in about 65 s on the pod. A movie rendered live takes about a minute; a finished one (m2) already exists if you want it instantly. If the browser blocks autoplay, press play. |

## 2. Key numbers
- **3D count (Laine + RECODE, 3D watershed):** 4,208 grains, of which **3,070 are whole** and 1,138 are cut by the region edge. Analysed volume about 1.2 mm^3 (disc radius about 740 um, 256 slices).
- **Whole grains, equivalent sphere diameter:** mean 61 um, **median 52 um**, mode about 41 um, std 23 um (CV 0.38), range 33-116 um, 25-75 % = 41-84 um, 10-90 % = 37-96 um.
- **Volume-weighted:** mean 85 um, Sauter D32 79 um. 47 % of grains are below 50 um, 29 % above 80 um. Number density about 3,500 per mm^3, solid fraction about 63 %.
- **2D cross-section histogram (step 7):** median 64 / 61 um (FBP / denoiser), n = 51.6 k / 62.2 k. These are cross-sections, not grains.
- **Intensity (step 2):** view 0 = 49, view 1 = 111 (+8 %), view 2 = 106, view 3 = 104.5, then 102.6 counts.
- **Flyover (step 10):** 240 frames, 24 fps, 10 s, 1280 x 480 (two panels side by side), render about 65 s, file about 4 MB, mp4 (H.264). The movie is rendered from a private copy of the scene, so your panels are not touched while it renders.

## 3. Caveats to state, not hide
1. Counts depend on the watershed splitting. I did not test how much the 4,208 changes with the parameters (a 3 min rerun each). Say "about 4,200".
2. Small grains below about 33 um are not counted (area filter and minimum separation), so small beads at the noise level are missing.
3. No ground truth. Nothing here is validated against a reference grain count.
4. The size-coloured volume comes from slice-by-slice 2D segmentation, so a grain's colour drifts a little from top to bottom. A true 3D label volume was not saved.
5. The denoiser (Laine + RECODE) is trained on this same scan (self-supervised). Do not present them as generalising to other data.
6. RECODE here is the ungated version.
7. 3D view: only the outer layer of grains is visible; the orthoslices show all sizes.
8. The flyover shows the orthoslices at the current cursor (z = 232, near the top of the volume), so the horizontal plane cuts the top layer. For a central cut, set the z slider near 128 before asking for the movie (the other viewers then show slice 128 too).
9. The flyover is a turntable at a fixed elevation; TomoHub has no free camera path.

## 4. Likely questions
- "Why two groups of sizes?" We see them in the data; I do not know the sample preparation, so say so.
- "Is the threshold automatic?" Yes, global Otsu on each volume inside a disc (radius 0.40 of the width), so the corner streaks do not enter.
- "Can it separate touching grains?" Yes, that is what the watershed does; it is the step behind the size histogram and the count.
- "How long does it take?" Reconstruction in TomoHub: about 1 min on the A100 pod. Mask and 2D grain sizes for all 256 slices: about 35 s per volume. 3D watershed: about 160 s.
- "Why not 3D from the start?" The 3D count was added last; the earlier panels use the 2D segmentation per slice.
- "Can I get the movie as a file?" Yes: `/mydata/sdate/shared/tomohub/workspaces/hourglass_bottom_500us/movies/m2/movie.mp4` (m1 is an earlier version with the older panel ids).
- "Can the movie fly through the grains?" No, only a turntable around the volume, or a sweep through slices (z, y or x) or through projections.

## 5. Before the demo: checklist
1. Start the pod (about 1 min to Running):
   `runai workspace submit tomohub-viewer2 -p sdate-luisb -i lfbarba/tomohub:0.1 --gpu-request-type portion --gpu-portion-request 0.5 --node-type A100 --large-shm --cpu-core-request 4 --cpu-core-limit 10 --cpu-memory-limit 64G --preemptibility preemptible --command -- env PYTHONPATH=/myhome/tomohub/src tomohub serve --workspace /mydata/sdate/shared/tomohub/workspaces --root /myhome/tomohub --root /mydata/sdate/shared --root /myhome/data --host 0.0.0.0`
   The `PYTHONPATH` part is required: the image is older than `import_volume`. Wait for `runai workspace logs tomohub-viewer2 -p sdate-luisb` to show "TomoHub: UI".
2. Port-forward UI and MCP (sandbox background processes): `setsid nohup runai workspace port-forward tomohub-viewer2 -p sdate-luisb --port 8090:8090 &` and the same for `8775:8775`. Open `http://127.0.0.1:8090/` and reload the tab. (During the rehearsal the demo viewer was a second process on 8091/8776; the pod's own viewer is on 8090/8775. Use only one of them, because both write the same `scene.json`.)
3. Check state: `curl -s localhost:<ui port>/state` should show scan `hourglass_bottom_500us`, 1996 selected, rotation centre 341.5, volumes r1-r18 `done`. On a truly fresh viewer the scan is not open until step 1 (Claude opens it with the first panel).
4. Start from an empty scene: `python3 /myhome/tomohub/spike/demo_hourglass500/scene_clear.py` removes all panels and keeps data and caches. Saved scenes: `scene.demo_final.json` (older layout, no movie) and `scene.demo_final_with_movie.json` (with the movie panel) in `/mydata/sdate/shared/tomohub/workspaces/`. Both predate dropping the Laine-only viewers (p6, p7).
5. Ask Claude for one panel and check it renders before the audience arrives (a 3D snapshot takes about 1 s). Check also that the movie panel plays (step 10), because I could only check the poster frame, not playback in your browser.
6. RunAI token: if `runai` fails, `runai login` is your step.

## 5b. Layout and fresh viewer
- Panel ids on a fresh viewer: p1 projection, p2-p3 intensity plots, p4 FBP/denoiser curtain, p5 mask, p8 size curtain, p9 histogram, p10 3D, p11 ortho, p12 statistics, p13 movie (p6, p7 do not exist: the Laine-only viewers were dropped).
- **Plots stay half width** (histogram and statistics side by side): full-width plot cards request pictures over 1600 px, which TomoHub rejects, so they stay blank.
- A truly fresh viewer is a new process with no saved scene: stop the second viewer (`runai workspace exec tomohub-viewer2 -p sdate-luisb -- kill <pid>`), move `workspaces/scene.json` aside, start it again (see section 5 and memory). Then `python3 run_demo_steps.py 8091 8776 5 <outdir>` rebuilds all 10 steps in about 4 minutes, or I do them one by one from the conversation.

## 6. Pitfalls seen during the rehearsal
- Projection mode: attenuation looks almost black (outlier pixels stretch the colour range). Use the transmission view ("corrected"). It once switched back to counts by itself: check that the title says `[corrected]`.
- Panel IDs after a restart stay the same, but a browser edit (moving or deleting panels, switching to one column) is saved in `scene.json`. Switching to one column makes new two-column placements fail with "does not fit in 1 columns".
- The curtain divider and the zoom are saved in the scene too, so a dragged divider stays where it was; double-click the panel to fit.
- The Claude-side MCP client times out through the port-forward. Claude works through the HTTP API and raw JSON-RPC instead; this is invisible to you but a call can take a few seconds.
- 3D: colormaps allowed are gray, viridis, magma, inferno, cividis, coolwarm, RdBu_r. Small values are drawn more transparent, so the small grains fade in volume mode.
- Movie: the job needs the 3D view and the orthoslices to exist first (it films panel ids). Moving the cursor or the camera in the browser changes what it films; the first frame uses the saved camera.

## 7. Where things are
- Workspace: `/mydata/sdate/shared/tomohub/workspaces/hourglass_bottom_500us/` (volumes r1-r18, links into the files below).
- Reconstructions: `/mydata/sdate/shared/recode/volumes/hourglass_bottom_500us/{native,laine_halves,laine_halves+recode_photon}.npy`.
- Masks, size volumes, statistics: `/mydata/sdate/shared/tomohub/imports/hourglass_bottom_500us/full/`.
- Scripts: `/myhome/tomohub/spike/demo_hourglass500/` (`run_demo_steps.py` = all ten steps, `seg_full.py`, `count3d.py`, `mcpcall.py`, `tl.py`, `scene_clear.py`).
- Movies: `/mydata/sdate/shared/tomohub/workspaces/hourglass_bottom_500us/movies/` (m1 earlier, m2 from the fresh-viewer rehearsal).
- Volume ids: r9 FBP, r11 denoiser (Laine + RECODE), r12 and r14 Otsu masks (FBP, denoiser), r15 and r17 size-coloured volumes (FBP, denoiser); r10, r13, r16 are Laine-only and are not used in this demo. r1-r8 are earlier 2-slice volumes, r18 is a duplicate FBP.
