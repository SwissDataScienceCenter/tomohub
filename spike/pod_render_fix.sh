#!/bin/bash
# Pod-side: install the GL runtime libs the pip VTK wheel needs for off-screen rendering, then re-run the render probe.
OUT=/mydata/sdate/shared/tomohub/m0
{
echo "before:"; ls /usr/lib/x86_64-linux-gnu | grep -E "^libEGL\.so|^libOSMesa"
DEBIAN_FRONTEND=noninteractive apt-get update -qq 2>&1 | tail -2
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libosmesa6 libegl1 libgl1-mesa-dri xvfb 2>&1 | tail -3
echo "after:"; ls /usr/lib/x86_64-linux-gnu | grep -E "^libEGL\.so|^libOSMesa"; which xvfb-run
cd /myhome/tomohub/spike && python -c "import json,gpu_check;print(json.dumps(gpu_check.render_all(),indent=1))"
} > $OUT/render_fix.log 2>&1
