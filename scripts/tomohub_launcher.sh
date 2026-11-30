#!/bin/bash --noprofile --norc
# tomohub_launcher.sh: lean setup for TomoHub RunAI pods, then run the command given.
# Use it INSIDE the remote command, never around the local `runai submit`:
#   runai workspace submit NAME ... --command -- bash /myhome/tomohub/scripts/tomohub_launcher.sh python -m tomohub ...
# (Unlike sdate_launcher.sh it does not source sdate's setup.sh: no ssh, texlive or ffmpeg set-up; the image already has torch, cupy and astra.)

if [[ $# -eq 0 ]]; then echo "usage: $0 <command...>"; exit 1; fi
COMMAND="$*"

cd /myhome/tomohub || exit 1
# GL runtime the pip VTK wheel needs for off-screen rendering (without libosmesa6/libegl1 it segfaults, M0 finding)
if ! ldconfig -p | grep -q libOSMesa; then
    DEBIAN_FRONTEND=noninteractive apt-get update -qq >/dev/null 2>&1
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libosmesa6 libegl1 libgl1-mesa-dri xvfb >/dev/null 2>&1
fi
# dependencies the image may lack; --no-deps for our own editable installs so pip never re-resolves torch
python -m pip install --quiet aiohttp pillow pyvista trame trame-vtk trame-vuetify trame-client 'mcp>=2,<3' uvicorn scipy tifffile h5py matplotlib 2>&1 | tail -2
python -m pip install --quiet --no-deps -e /myhome/astra-torch 2>&1 | tail -1
python -m pip install --quiet --no-deps -e . 2>&1 | tail -1

echo "[launcher] running: $COMMAND"
eval "$COMMAND"
rc=$?
echo "[launcher] command exited with $rc"
exit $rc
