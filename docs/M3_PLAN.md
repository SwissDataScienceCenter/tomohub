# M3 plan: reconstruction jobs, then the slice viewer

Agreed order of the design (DESIGN.md): reconstruction jobs, pyramid, Slice viewer, per-axis local cache. Split so that each part can be tried:

**M3a (first): Recipe, worker, registry, a simple slice panel.**
- `Recipe` (validated JSON): filter, pad_factor, destripe kernel, row range, binning, the Rotation centre (default: the Scan's committed one; required), output dtype, backend. The Selection is the Scan's, resolved and stored with the Reconstruction.
- A Reconstruction job runs in a **worker process** (`python -m tomohub.worker`), reading projection row blocks (memory budget), correcting to attenuation, destriping, padded FBP (GPU `astra_torch` on the pod, numpy reference otherwise), writing `volume.npy` block by block with a `status.json` (resumable after preemption, cancellable). Volume axes: (detector row, y, x).
- Registry in the Workspace: `recons/<id>/{recipe.json, scan.json, status.json, volume.npy, meta.json}`; MCP `run_job(kind="reconstruct", ...)`, `jobs`, `reconstructions`; the Status lists running jobs with progress.
- The CPU reference is for tests and small scans: a job estimated above 10 minutes on the CPU is refused unless forced, and the estimate is stated before launch.
- `slice` panel: one axis, one index, colour range, drawn on the server (like the M1 sinogram). Enough to look at a Reconstruction.

**M3b: pyramid and the Slice viewer** (three Orthoslices, client-drawn tiles, linked crosshair, shared range, level-of-detail while scrubbing).
**M3c: the per-axis local cache** (M0: a cold x-slice of a 16 GB C-order volume costs a full read) and the redefined "open to first image".

Checks at the end of M3a: a phantom Scan reconstructs to its exact attenuation values (a quantitative test), a resumed job equals an uninterrupted one, and file_4 with the committed centre 1009.2 on a GPU pod.
