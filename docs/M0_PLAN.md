# M0 plan: spike

Throwaway code in `spike/`; results go to `docs/M0_FINDINGS.md`. M0 passes when every number below is measured on real hardware and written down, whether or not the budget is met.

## Questions and the script that answers each

| # | Question | Where | Script |
|---|---|---|---|
| 1 | What does an orthogonal slice cost from a C-order `.npy` (z, y, x slices; cold and warm; full and decimated) compared with a chunked HDF5 copy? A C-order x-slice touches every page of the file, so this may decide whether level 0 can stay in the source file. | sandbox (small), pod (2000x2000x1000) | `io_bench.py` |
| 2 | How long does building the pyramid take (sequential read throughput), and when is a coarse level usable? | sandbox, pod | `io_bench.py` |
| 3 | Tile latency: server time to cut, window and encode a slice tile, and the round trip in a browser, with newest-wins dropping under a fast slider drag. | pod | `tile_server.py` (+ its page) |
| 4 | Does the agent reach a server in the pod: exposed port (external URL), `runai workspace port-forward`? | pod + sandbox | `tile_server.py`, `pod_m0.sh` |
| 5 | In the pod image: `astra.use_cuda()`, CuPy, torch CUDA, an ASTRA 3D parallel forward projection and the `astra_torch` laminography FBP on a small phantom, with timings. | pod | `gpu_check.py` |
| 6 | Can the pod render 3D off-screen (OSMesa, EGL or Xvfb), and how fast is a 256^3 volume rendering? | pod | `gpu_check.py` |

## Acceptance numbers (from DESIGN.md)

2000x2000x1000 float32 opens to a first image in under 5 s; coarse scrub under 100 ms; the viewer stays responsive in the slow-disk case; the link works with a Snapshot-sized payload returned to the agent; `astra.use_cuda()` is True and a 3D render works in the pod image.
