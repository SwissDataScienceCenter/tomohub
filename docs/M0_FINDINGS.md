# M0 findings

2026-11-26. Spike code in `spike/`; raw results in `/mydata/sdate/shared/tomohub/m0/` (`gpu_check.json`, `io_stress.json`/`.err`, `io_parallel.json`, `render*.log`, `df.txt`). Pod: `tomohub-m0`, A100 80GB as a 0.2 slice (16 GB visible), 16 cores, 64 GB cgroup, image `lfbarba/sdsc_image:1.0.1`. Sandbox numbers are marked as such.

## Verdict against the acceptance numbers

| Target | Result |
|---|---|
| 2000x2000x1000 opens to a first image in < 5 s | **Met only for the first z-slice** (cold 0.33 s for a 16 MB plane). Not met for the full set of Orthoslices or for any pyramid level on first open: nothing but the raw file exists, and a pass over it costs 2 to 8 minutes (see storage). |
| Coarse slice scrub < 100 ms | Server side **2 to 6 ms** (levels >= 2, from the page cache). End to end it is bound by the link: **107 ms median** through `runai port-forward`, about 85 ms through the external URL (both measured from the sandbox). Only a coarse volume held in the browser removes the round trip. |
| Viewer stays responsive with slow disk | **Met after one fix.** The first browser test **got stuck**: the spike server drew full-resolution y and x planes on page load, read everything from one 4-worker pool and could not cancel a read in progress, so a few cold reads (24 s for y, minutes for x) starved every request. Fixed with (1) coarse levels (<= 600 MB) resident in RAM, (2) one read lane per axis for raw-file reads, (3) reads in blocks of 16 planes that stop when a newer request for the axis has arrived, (4) a page that starts at the coarse level. The user then reported it "works great" and posted the page's report (2026-11-27, Safari on macOS, pod reached through the external URL): **scrub round trip median 21 ms, p95 45 ms, max 66 ms (61 completed); release at level 2 median 39 ms (6 completed)**. The server counted 748 slices served, 2 dropped as stale and 1 read aborted mid-flight. |
| Link to the pod with a Snapshot-sized payload | **Met**, two ways (below). A 4 MB tile took 0.44 s through port-forward. |
| `astra.use_cuda()` and a 3D render in the pod | **Met**, after one fix (apt libraries). |

## Storage is the bottleneck, not compute

- Cold NFS reads (`/mydata/sdate/shared`, from the pod): **39 MB/s with one stream, 73 / 116 / 132 MB/s with 2 / 4 / 8 streams, no gain beyond 8** (about 130 MB/s, roughly a 1 Gbit/s link). With a single stream, block size matters (1 MB blocks 64 MB/s, 4 MB and larger about 124 MB/s). The sandbox measured 119 MB/s for the first 256 MB of a 1 GB file and 38 MB/s on an `/myhome` file; throughput varies by mount and time.
- The pod's local overlay disk (1.6 TB free): write 212 MB/s, read 85 MB/s single stream but **1150 MB/s with 16 streams**. A local cache is about ten times faster than the NFS share once read in parallel.
- A 16 GB volume therefore takes about **2 minutes at best (8 parallel streams) and 8 minutes naively** to read once. The pyramid build I wrote (one stream) took **495 s**, of which 464 s was reading; computing the 2x2x2 means is cheap (30 s) once the pairwise-halving form is used (the first reshape-and-mean version was compute-bound).

## Orthogonal slices of a C-order `.npy` (2000x2000x1000 float32, 16 GB)

| Slice | cold | warm (page cache) |
|---|---|---|
| z (contiguous plane) | 0.33 s | 7 ms |
| y | 24 s | 52 ms |
| x | **441 s** (extrapolated from 8 % read in 30 s) | 240 s (extrapolated; only part of the file was cached) |
| x, every 8th sample | 66 s | not measured |

An x-slice touches every page of the file, so it costs a full pass. The 1 GB sandbox test showed the same shape (z 0.10 s, y 1.4 s, x 12.9 s).

Chunked HDF5 with 64^3 chunks (no compression, 16 GB): z 31 s, y 15 s, x 37 s cold (x extrapolated from 85 %); warm z 0.24 s, y 0.38 s, x 3.8 s. It fixes the x-slice (12 times better) but breaks the z-slice (94 times worse): a slice reads every chunk it crosses, so read amplification equals the chunk edge (64x for 64^3 chunks). A smaller chunk edge lowers the amplification but multiplies the number of requests on NFS.

**Consequence.** Level 0 cannot stay in a plain `.npy` for interactive y and x slices at full resolution. See "Recommendations".

## Tile path (server side, pod, 2000x2000x1000 pyramid)

For a slice at levels 3 and 5 the cut takes under 6 ms; windowing to 8 bits 0.1 to 0.2 ms; zlib level 1 about 1.5 ms (level 3 tile, 250x250); PNG level 1 about 2 to 3 ms. At level 1 (1000x1000): 6 ms read, 10 ms window, 24 ms zlib, 43 ms PNG. At level 0 (2000x2000, warm): 8 ms read, 16 ms window, 105 ms zlib, 187 ms PNG, 4 MB raw. Raw 8-bit is cheapest to produce; at 4 MB it is network-bound. zlib saves only about 17 % on this noisy synthetic data, so use a fast codec only where the real data compresses.

Level sizes: level 3 is 125x250x250 = 7.8 MB as uint8 and level 2 is 62 MB, so **the whole coarse volume (level 3, or level 2 as 16-bit) fits in the browser** and scrubbing it needs no round trips.

## The link to the pod

- **External URL** (`--external-url container=8090`, `https://compute.datascience.ch/<project>/<workload>`): works from the sandbox **without credentials**, so anyone who knows the URL reaches the app (and, later, MCP and the data it can read). `--external-url` accepts `authusers=` and `authgroups=`; use them. **The ingress does not strip the path prefix**: the pod receives `/sdate-luisb/tomohub-m0/...`. The app must serve under a base path (the spike's server mounts a second copy under `/$RUNAI_PROJECT/$RUNAI_JOB_NAME`). The page must be opened with a trailing slash so its relative URLs resolve.
- **`runai workspace port-forward tomohub-m0 --port 8099:8090`**: works, serves from the root path, small GET 107 ms median / 126 ms p95. This is the agent's route if the external URL is authenticated.
- `runai workspace exec` works for running commands in the pod; it returns before a backgrounded script finishes, so results are read from files on the shared mount.

## GPU, ASTRA, rendering

- `astra.use_cuda()` True; ASTRA 2.4.1 (the sandbox has 2.3.1 without CUDA); torch 2.12.0+cu130, CuPy 14.1.0, `astra_torch` 0.1.0 (editable install from `/myhome/astra-torch`), numba missing in the pod image (present in the sandbox). A 3D parallel forward projection of a 128^3 phantom at 180 angles takes **54 ms**.
- `astra_torch.lamino.fbp_reconstruction_masked` runs on a 96^3 phantom (0.3 s, finite) but its output correlates only 0.50 with the phantom after trying all axis permutations (best `(0, 2, 1)`). The phantom is a sphere with an off-centre inclusion projected with plain `parallel3d` at 180 angles, so the lamino-angle convention (what `lamino_angle_deg=90` means) and the axis order must be pinned down against a known case in M3. Do not trust the laminography path until then.
- **Rendering needs apt libraries.** With the pip `vtk` 9.7.2 and `pyvista` 0.49.3 wheels and no system GL libraries, off-screen rendering **segfaults** (the wheel falls back to OSMesa, which is missing). After `apt-get install libosmesa6 libegl1 libgl1-mesa-dri xvfb` the default window class becomes `vtkEGLRenderWindow` and **a 256^3 volume renders in 4 to 6 ms per frame** (forced real draws); Xvfb (software) takes 69 ms. The GL renderer string was not captured, so "GPU" rests on the timing. `tomohub_launcher.sh` now installs these libraries.

## Recommendations (to take into M1 and M3)

1. **Never require a full pass to open a volume.** Show what exists: first the z-plane, then whatever pyramid levels have been built. Report build progress in the Status.
2. **Read with parallel streams** (8 or more, blocks >= 4 MB) for any pass over NFS data; one stream wastes 70 % of the link.
3. **Hold the coarse volume in the browser** (level where it is a few MB to tens of MB) and scrub it locally; request finer tiles only at rest. This is the only way to beat the link's round trip.
4. **Use the pod's local disk as a disposable cache** for fast access, and the NFS share for what must persist (pyramid levels >= 1, Reconstructions, Workspaces). The local cache holds either per-axis contiguous copies (each slice orientation reads a contiguous plane, 3 times the disk) or small-edge chunks; per-axis copies are simpler and give amplification 1. The build is one parallel pass over the source.
5. **For volumes TomoHub reconstructs itself, write the pyramid (and the per-axis copies) during or right after the reconstruction**, when the data is already in memory or on fast disk. The expensive cold pass over NFS then only affects volumes that come from outside.
6. **Serve under a configurable base path** and restrict the external URL to named users or groups; plan MCP over port-forward.
7. **Redefine "open to first image"**: first z-plane under 1 s cold, coarse volume under about 30 s on first open (strided parallel reads), full pyramid in the background. Budgets for scrub are RTT-bound; state them as "server time plus link RTT".

## What the browser report adds

- **The user's round trip is about 21 ms median, not the 85 to 107 ms measured from the sandbox.** The sandbox path (ingress or port-forward) is slower than a user's browser; the sub-100 ms scrub budget is met end to end from the user's machine even without a browser-resident volume. Keep the resident coarse volume as an option, not a requirement.
- **Only 67 of 1315 slider events completed.** The spike page aborts the in-flight request whenever the slider fires again; with events every 10 to 16 ms and a 21 ms round trip, nearly every request is cancelled before it answers, so frames appear mainly when the slider pauses. (The page's "aborted" counter is also inflated: it counts every replaced request, finished or not.) Rule: **ack-gated, latest-wins** (one request in flight per axis, the newest position queued, sent when the answer arrives), as tt_viewer's P14 did for the minimap. That gives about one frame per round trip (about 40 fps here) instead of one per pause.

## Design rules the stuck test added

- **Never share one pool between fast and slow reads.** Reads from the raw file go in their own lanes (one per axis); anything resident in memory has its own.
- **Every long read must be abortable between blocks** and must check whether its request is still the newest. A client abort alone does not stop server work.
- **A page load must not trigger a slow read.** Start at the coarse level; fine levels only on rest and only after the coarse image is up.
- These are the invariants of DESIGN.md ("Responsiveness invariants"), now with a reproduction: `spike/tile_server.py`.

## Open at the end of M0 (status 2026-11-27)

| Item | Status |
|---|---|
| Browser-side measurement | **Closed**: median 21 ms, p95 45 ms (see above). |
| Level-0 cache for y and x slices (recommendation 4) | **Decided 2026-11-27 (user: go with recommendations)**: local per-axis cache, levels >= 1 on the share; built in M3. |
| "Open to first image" redefinition (recommendation 7) | **Decided 2026-11-27**: first z-plane < 1 s, coarse volume ~30 s, full pyramid in the background. |
| Authenticated external URL (`authusers=`/`authgroups=`) | **Open**: test with the first M1b pod; the agent then needs port-forward. |
| GL renderer string (is EGL really on the GPU?) | **Open, low priority**: capture in the first pod that renders 3D (M3/M5). |
| Read time of a real projection stack in a pod | **Moves to M1b**: time file_1 (18.9 GB TIFF folder) from the pod. |
| h5 with other chunk shapes | **Dropped**: superseded by the per-axis cache decision. |

## Housekeeping

The M0 pod is deleted. Test files in `/mydata/sdate/shared/tomohub/m0/stress/` (about 35 GB: `vol.npy` 16 GB, `vol.h5` 16 GB, pyramid 2.3 GB) and `/mydata/sdate/shared/tomohub/spike_local/` (about 1.2 GB) are **kept for benchmarks** (user, 2026-11-27).
