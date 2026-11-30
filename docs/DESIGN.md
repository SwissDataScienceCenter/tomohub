# Design decisions

Running record of what was agreed in the grill session of 2026-11-25/26. Vocabulary is in [../CONTEXT.md](../CONTEXT.md); hard-to-reverse decisions have an ADR in [adr/](adr/). Modelled on `tt_viewer` (`/myhome/tt_viewer`, see its `docs/HANDOFF_TOMOGRAPHY_TWIN.md`); the code is copied from it and then diverges, there is no shared library.

## Purpose and scope

A person and an agent look at one Scan, find and fix problems in the Projections, run GPU reconstructions and check them by Re-projection. Projection problems come first, reconstruction problems second. Parallel-beam CT and parallel-beam laminography from the start; cone beam later. Typical volumes are about 1000x1000xk with k < 1000; the stress case is 2000x2000x1000 float32 (16 GB). The system must scale with hardware (more RAM, more GPUs).

## Where it runs

- Deployed as its own RunAI workspace with GPUs and more RAM ([ADR 0003](adr/0003-workbench-on-a-gpu-node.md)). Development and tests run on the CPU sandbox, which has a 32 GB cgroup limit and no CUDA (`astra.use_cuda()` is False).
- Agent and browser reach the pod through an exposed port; `runai workspace port-forward` and `runai` ssh are the alternatives for development. M0 measures which works.
- Code and venv live in `/myhome/tomohub`. Large files default to `/mydata/sdate/shared/tomohub` (`--data-dir`), never `/myhome` or `/root`; disposable files to `--tmp-dir`. These are defaults, not rules; a startup check refuses a `--data-dir` on the container's root filesystem.
- Ports: UI 8090, MCP 8775; test instances 8091 and 8776. Bind to localhost.
- RunAI workloads are preemptible: state lives on disk, jobs write chunks and resume.

## Architecture

- Slices are drawn in the browser from tiles of a multi-resolution pyramid streamed by the server; 3D and Snapshots are drawn on the server ([ADR 0001](adr/0001-client-drawn-slices-server-drawn-3d.md)). trame is the shell.
- Responsiveness invariants: every disk read runs off the event loop and is cancellable; the newest request wins and stale ones are dropped; a read that misses its deadline (about 150 ms) shows the coarse level while the fine one keeps loading; slow I/O appears in the Status; the client sends ack-gated, latest-wins requests (one in flight per axis, never abort-on-every-event); raw-file reads, resident levels and the UI use separate lanes; every long read checks between blocks that it is still wanted.
- One process serves the UI and MCP; Operations and jobs run in worker processes and never in the viewer ([ADR 0002](adr/0002-agent-code-runs-in-workers.md)); Readers run in-process.
- The Scene is a JSON document changed only by validated merge-patch, saved on every change, 20-deep undo, panel ids never reused, parameter specs generate the agent's instructions (all as in tt_viewer).
- Link groups: Cursor, zoom and pan, colour range and camera are linked separately per panel; default is one group `g0` for everything; Fourier panels have their own Cursor group.
- Volumes carry a per-volume integer offset and crop; no resampling. Compared Volumes must share a Grid after that.

## Data

- A Scan is described by `scan.json` in its Workspace (where the darks, flats and projections are, how angles are given, pixel size, Geometry). The viewer proposes it; a person or the agent confirms. Built-in Readers: TIFF folder, HDF5, `.npy`, Zarr/OME-Zarr, raw binary + sidecar. Any other format (for example `.dmp`) is a Reader the agent writes.
- Display modes: counts, dark/flat corrected, attenuation.
- A Selection (expression + resolved list) and a Detector mask are chosen by the user or the agent. Nothing is excluded automatically; the viewer and its plots help find outliers.
- The pyramid is built in the background from 2x mean downsampling (in-plane only for thin volumes), stored as float32 next to its Volume (persistent, on the data share). **M0 result:** level 0 cannot stay in a plain C-order `.npy` for y and x slices (a cold x-slice of a 16 GB volume costs a full read, 441 s); a local per-axis cache is proposed, to be confirmed. The share delivers about 130 MB/s with 8 parallel readers and 39 MB/s with one, so a volume is never read in one pass to open it. See `M0_FINDINGS.md`.

## Reconstruction

- Rotation centre: opposite-pair registration and a one-row reconstruction sweep with a sharpness metric; centre-of-mass is a built-in Operation; tilt is estimated, corrected only on request.
- Recipe: Selection, dark/flat, `-ln`, Detector mask fill, destripe (kernel 31), padding (`pad_factor=2.0`), FBP with a chosen filter (Ram-Lak default), region and binning, output dtype. Saved with the Reconstruction. Paganin and iterative algorithms later.
- ASTRA through `astra-torch` (external library); the padding and destripe code is copied from sdate. A small CPU reference projector (parallel and laminography, about 64^3) is used for tests here; GPU tests are marked `gpu` and run in a RunAI job.
- Re-projection error: Residual in attenuation by default over all Projections, excluded ones marked; says plainly it is not a held-out metric.

## Agent interface (MCP)

`status`, `list_data`, `apply`, `snapshot`, `probe`, `describe`, `undo`, `history`, `reload_sources`, and one `run_job(kind, ...)` (operation, reconstruct, centre, reproject, movie) with inline code and an optional "save as"; `jobs` lists, polls and cancels. Arrays never travel through MCP; code travels as text. The operator skill may not edit TomoHub source and must state a heavy job's size before launching it.

## Performance budgets (targets, frozen only after M0)

Coarse slice scrub under 100 ms; full-resolution slice on release under 0.5 s from page cache (cold NFS reads reported, not hidden); pan and zoom instant; Ortho view from a level about the displayed size; Volume panel 3D data capped near 256^3 on CPU and 512^3 on a GPU node; Snapshot under 2 s on CPU; open to first image under 5 s. A missed target is reported as a finding.

## Build order

M0 spike; M1 Scan, Projection panel with Display modes, Sinogram, frame statistics, Selections, Detector masks, MCP skeleton; M2 rotation centre; M3 reconstruction jobs, pyramid, Slice viewer; M4 Re-projection and the Projection-error panel; M5 side-by-side comparison, Fourier, Ortho view, Volume panel; M6 movies (slice sweeps, projections over angles) and the operator skill. Each milestone writes a findings document.

## Testing

Unit tests on a synthetic phantom and sinogram (reference projector checked against an analytic sphere); end-to-end over MCP against the real server including a restart; headless browser tests (including a slow-disk case); a UI-wiring guard against trame's silently dropped arguments; `gpu` tests in a RunAI job.
