# The tool is a reconstruction workbench that runs on a GPU node, not only a viewer

On 2026-11-26 the scope changed from "visualise reconstructions" to the central place where a scientist, with the agent, inspects the measured Projections, fixes projection problems (Excluded projections, Rotation centre, corrections), launches GPU reconstructions (first ASTRA FBP, standard and laminography parallel beam) and checks them by Re-projection. It is deployed as its own RunAI workspace with GPUs and more RAM; development and tests run on the CPU sandbox.

This reverses the earlier assumption that the viewer is CPU-only and heavy compute lives elsewhere: reconstruction jobs and Re-projection run as worker processes on the same node as the viewer, using its GPUs. The worker/viewer split of ADR 0002 stays, so a long job or a crashing snippet cannot freeze the viewer.

The viewer is no longer read-only on the user's data tree: it writes a Workspace per Scan (analysis state, Reconstructions, logs). The measured data is still never written to.

Rejected: keeping reconstruction outside the tool (the scientist would leave the place where the problems were found); submitting every job as a separate RunAI job from the viewer (adds scheduling latency for quick-look reconstructions of a few rows; may return later for very large runs).

## Status

accepted

## Consequences

- ASTRA's 3D parallel and laminography paths need CUDA, which this sandbox lacks (`astra.use_cuda()` is False). Tests here need a CPU reference path for small volumes; the GPU path is verified on the GPU node.
- RunAI workloads here are launched preemptible, so job state lives on disk and jobs resume from written chunks.
- The agent runs in the sandbox while the viewer runs in a pod: how the agent reaches the MCP server is a deployment decision to settle in the M0 spike.
- The glossary gains Scan, Geometry, Rotation centre, Excluded projection, Recipe, Reconstruction job, Re-projection, Residual and Workspace.
