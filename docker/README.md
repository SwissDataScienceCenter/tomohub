# TomoHub image (GPU node)

One image holds the viewer and everything its jobs need: ASTRA 2.3.1 (CUDA build) + CuPy + astra-torch for reconstruction and re-projection, torch 2.8.0 for Fourier volumes, VTK 9.7.2 (EGL) for server-side 3D pictures, ffmpeg for movies.
The viewer runs on the GPU node and starts its jobs there: there is no scheduler integration, so the platform only has to run this one container with a GPU.

## Build and push (needs network; 10-20 min; ~10 GB)

```
docker build -f docker/Dockerfile -t lfbarba/tomohub:0.1 .
docker push lfbarba/tomohub:0.1
```
Build-time checks fail the build early: ASTRA must be the CUDA build, the VTK wheel must have EGL, every TomoHub module must import, ffmpeg must have libx264.

## Check on a GPU machine (exit code 0 = fine)

```
docker run --rm --gpus all lfbarba/tomohub:0.1 python /opt/tomohub/smoke_test.py
```
It starts the viewer on a synthetic phantom and drives it through MCP: GPU reconstruction (ASTRA), pyramid, re-projection, Fourier volume, a movie. Server-side 3D snapshots are checked last and only warn
(they need the NVIDIA `graphics` driver capability; the browser draws the 3D panels itself either way).

## Run

```
docker run --rm --gpus all -p 8090:8090 -p 8775:8775 \
    -v /big/disk/workspaces:/workspaces -v /path/to/data:/data:ro lfbarba/tomohub:0.1
```
UI `http://localhost:8090/`, MCP `http://localhost:8775/mcp` (`claude mcp add --transport http tomohub http://localhost:8775/mcp`). There is **no login**: publish the ports only on a trusted network, or forward them (ssh, `runai workspace port-forward`).
`/workspaces` (Workspaces: reconstructions are GBs each, mount a big disk) and `/data` (read-only data the viewer may open) are the defaults of the command; override the command to change them, e.g.
`tomohub serve --workspace /w --root /raw --root /scratch --host 0.0.0.0`. Environment: `TOMOHUB_WORKSPACES` (default workspace root), `TOMOHUB_GL=egl|osmesa` (server-side 3D window).

Without `--gpus all` (or on a node without NVIDIA drivers) the viewer still starts and browses data, but big jobs are refused or fall back to the slow numpy reference.

## RunAI

Use the image in place of `scripts/tomohub_launcher.sh` (nothing to install at start):
`runai workspace submit NAME -i lfbarba/tomohub:0.1 -p <project> --gpu-request-type portion --gpu-portion-request 0.5 --node-type A100 --large-shm --cpu-core-request 4 --cpu-core-limit 10 --cpu-memory-limit 64G --preemptibility preemptible --command -- tomohub serve --workspace /mydata/... --root /mydata --host 0.0.0.0`
(under RunAI the page is also served under `/$RUNAI_PROJECT/$RUNAI_JOB_NAME/`).

## Development

Mount the checkout and shadow the installed copy: `-v /myhome/tomohub:/myhome/tomohub -e PYTHONPATH=/myhome/tomohub/src` (restart the viewer after a change).

## Versions

CUDA 12.9 runtime libraries from conda-forge (ASTRA) next to torch's own CUDA 12.8 wheels is the combination that runs on the A100 nodes. To change a version, change it in the Dockerfile, rebuild, run the smoke test.
Build in a RunAI/Kubernetes job without Docker: `docker/kaniko_build.sh` (kaniko; needs a Docker Hub token in `/myhome/.dockerhub/config.json`; see its header).
`ASTRA_TORCH_REF` (build argument) is the pinned astra-torch commit.
