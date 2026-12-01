# TomoHub

Workbench for tomography: a scientist and an AI agent inspect the measured projections, fix projection problems (selections, detector masks, rotation centre), launch GPU reconstructions and check them by re-projection.

Status: **M6** (projection analysis, rotation centre, reconstruction jobs, pyramid and Slice viewer, re-projection and projection error, Fourier volumes and spectra, overlays and per-slice differences, 3D Ortho view and Volume panel, movies, MCP; operator skill `tomohub-operator`). Vocabulary: [CONTEXT.md](CONTEXT.md). Decisions: [docs/DESIGN.md](docs/DESIGN.md), [docs/adr/](docs/adr/). Findings: [M0](docs/M0_FINDINGS.md), [M1](docs/M1_FINDINGS.md), [M2](docs/M2_FINDINGS.md), [M3a](docs/M3A_FINDINGS.md), [M3b/c](docs/M3B_FINDINGS.md), [M3d](docs/M3D_FINDINGS.md), [M4](docs/M4_FINDINGS.md), [M5 plan](docs/M5_PLAN.md), [M5a](docs/M5A_FINDINGS.md), [M5b](docs/M5B_FINDINGS.md), [M5c](docs/M5C_FINDINGS.md), [M6](docs/M6_FINDINGS.md).

Reconstruction-only work (no projections): `import_volume(workspace, path)` (MCP) brings a .npy / HDF5 / TIFF volume into a Workspace without projections; the page then hides the projection slider and display mode. See CONTEXT.md, *Reconstruction-only Workspace*.

## Install and run

```
python -m venv .venv && .venv/bin/pip install -e . && .venv/bin/pip install pytest playwright
.venv/bin/tomohub serve --workspace /mydata/sdate/shared/tomohub/workspaces --root /myhome/data
```
UI on http://127.0.0.1:8090/ (also under `/$RUNAI_PROJECT/$RUNAI_JOB_NAME/` in a RunAI pod: open it with the trailing slash), MCP on http://127.0.0.1:8775/mcp.
Register with Claude Code: `claude mcp add --transport http tomohub http://127.0.0.1:8775/mcp`.
Deployment model: the viewer runs on the GPU node and its jobs (reconstruction, re-projection, Fourier, pyramids, movies) run on that same machine; there is no remote dispatch. `spike/pod_serve_test.sh` runs the whole workflow on a GPU node through MCP (passed 2026-11-30 on an A100 pod).
Container image for a GPU node (everything installed, built from `docker/Dockerfile`; see `docker/README.md`, smoke test `docker/smoke_test.py`).
In a RunAI pod start it through `scripts/tomohub_launcher.sh` (it installs the GL libraries the pip VTK wheel needs). Do not expose the external URL without `authusers=`.

## Tests
`.venv/bin/python -m pytest` (unit, MCP end to end with a restart, headless browser incl. a slow-disk case; browsers: `PLAYWRIGHT_BROWSERS_PATH=/myhome/tt_viewer/.browsers`).
