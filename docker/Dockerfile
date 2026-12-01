# TomoHub on a GPU node: the viewer (browser page + MCP server) and every job it starts (ASTRA reconstruction and re-projection, torch Fourier volumes, pyramids, movies).
#
# Build (from the repository root; needs network access, takes 10-20 minutes, the image is about 10 GB):
#     docker build -f docker/Dockerfile -t lfbarba/tomohub:0.1 .
# Check it on a machine with an NVIDIA GPU (a few minutes, exit code 0 = fine):
#     docker run --rm --gpus all lfbarba/tomohub:0.1 python /opt/tomohub/smoke_test.py
# Run it:
#     docker run --rm --gpus all -p 8090:8090 -p 8775:8775 -v /big/disk/workspaces:/workspaces -v /path/to/data:/data:ro lfbarba/tomohub:0.1
# (UI http://localhost:8090/, MCP http://localhost:8775/mcp. There is no login: do not publish these ports on an untrusted network.)
#
# Stack (the combination validated on the A100 nodes, 2026-11): Python 3.10, CUDA 12.9 runtime libraries from conda-forge for ASTRA 2.3.1 (the CUDA build, not the CPU build) and CuPy 13.5.1 (astra-torch needs it),
# torch 2.8.0 (cu128 wheels bundled with it), VTK 9.7.2 (EGL for server-side 3D pictures), ffmpeg (H.264 movies). The host only needs a recent NVIDIA driver (570 or newer is the safe choice for CUDA 12.8/12.9 runtimes).
FROM nvidia/cuda:12.8.1-base-ubuntu22.04

# The NVIDIA container runtime injects the driver libraries; "graphics" adds the EGL ones that VTK uses for server-side 3D snapshots (the browser's WebGL drawing does not need it).
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

# System packages: GL/EGL runtime for VTK (EGL needs the glvnd vendor file below to find the NVIDIA library the runtime injects), ffmpeg for movies, tools to fetch conda.
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates wget bzip2 \
        ffmpeg \
        libegl1 libopengl0 libgl1 libglx0 libgl1-mesa-dri libosmesa6 \
        libx11-6 libxt6 libxext6 libxrender1 libsm6 \
 && rm -rf /var/lib/apt/lists/* \
 && mkdir -p /usr/share/glvnd/egl_vendor.d \
 && echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

# Miniforge (conda-forge only): ASTRA's CUDA build is distributed through conda-forge. The environment is built in one solver run so numpy/scipy/astra are consistent.
# CONDA_OVERRIDE_CUDA stands in for the GPU driver, which does not exist at build time (libastra depends on the virtual package __cuda).
# The build-string patterns force the CUDA builds: conda-forge also has CPU-only astra-toolbox builds, which would silently reconstruct nothing on the GPU.
RUN wget -q -O /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh \
 && bash /tmp/miniforge.sh -b -p /opt/conda \
 && rm /tmp/miniforge.sh \
 && CONDA_OVERRIDE_CUDA=12.9 /opt/conda/bin/conda create -y -n tomohub --override-channels -c conda-forge \
        python=3.10 numpy=2.2.6 scipy=1.15.2 \
        "astra-toolbox=2.3.1=cudapy310*" "libastra=2.3.1=cuda12.9*" cuda-version=12.9 \
        cupy=13.5.1 \
 && /opt/conda/bin/conda clean -afy
ENV PATH=/opt/conda/envs/tomohub/bin:$PATH

# Python packages (versions of the tested set). torch is pinned to the version validated with this ASTRA; its wheel brings its own CUDA 12.8 libraries.
RUN pip install \
        torch==2.8.0 \
        vtk==9.7.2 \
        mcp==2.3.0 uvicorn==0.54.0 aiohttp==3.14.5 \
        h5py==3.16.0 matplotlib==3.10.9 pillow==12.3.0 tifffile==2025.5.10 \
        tqdm

# astra-torch (the PyTorch wrapper TomoHub reconstructs with; pure Python), pinned to a commit, from the GitHub tarball (no git needed). --no-deps: it must not touch torch/astra/numpy.
ARG ASTRA_TORCH_REF=fdf9d5b47309e4f687484e50fd6eb306d2ff16af
RUN pip install --no-deps "https://github.com/lfbarba/astra-torch/archive/${ASTRA_TORCH_REF}.tar.gz"

# TomoHub itself (a regular install: for development mount the checkout and set PYTHONPATH=/path/to/tomohub/src, which shadows this copy).
WORKDIR /opt/tomohub-src
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps . \
 && mkdir -p /opt/tomohub /workspaces /data
COPY docker/smoke_test.py /opt/tomohub/smoke_test.py
WORKDIR /workspaces

# Build-time checks (no GPU is needed for these): fail the build here, not on the cluster.
# ASTRA must be the CUDA build (astra.use_cuda() cannot be asked without a GPU, so the conda package names are checked); every module TomoHub imports must load; the viewer's command line must start.
RUN cd / && python -c "\
import astra, cupy, torch, scipy, numpy, vtk, mcp, aiohttp, h5py, tifffile, matplotlib, PIL; \
assert hasattr(vtk, 'vtkEGLRenderWindow'), 'this VTK wheel has no EGL window'; \
import astra_torch.lamino as l; l.fbp_reconstruction_masked; l._AstraLaminoOp; l._create_lamino_geometry; \
import tomohub, tomohub.hub, tomohub.recon, tomohub.worker, tomohub.fourier, tomohub.movie, tomohub.reproject, tomohub.mcp_server, tomohub.web; \
print('astra', astra.__version__, '| torch', torch.__version__, torch.version.cuda, '| numpy', numpy.__version__, '| cupy', cupy.__version__, '| scipy', scipy.__version__, '| vtk', vtk.vtkVersion.GetVTKVersion())" \
 && ls /opt/conda/envs/tomohub/conda-meta | grep -E '^astra-toolbox-2\.3\.1-cudapy310' \
 && ls /opt/conda/envs/tomohub/conda-meta | grep -E '^libastra-2\.3\.1-cuda12\.9' \
 && tomohub serve --help > /dev/null \
 && ffmpeg -hide_banner -encoders 2>/dev/null | grep -q libx264
# Informational only (conda and pip packages side by side can report harmless version notes); the checks above are the ones that fail the build.
RUN pip check || true

EXPOSE 8090 8775
# --host 0.0.0.0 so that the published ports reach it; override the whole command to run anything else (a platform's own `command` replaces it).
CMD ["tomohub", "serve", "--workspace", "/workspaces", "--root", "/data", "--host", "0.0.0.0"]
