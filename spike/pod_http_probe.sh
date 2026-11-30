#!/bin/bash
# temporary link probe on 8090 in the pod (killed afterwards); serves a stamp file
mkdir -p /tmp/probe && echo "tomohub-m0 link probe $(date +%T)" > /tmp/probe/stamp.txt && cd /tmp/probe
nohup setsid python -m http.server 8090 --bind 0.0.0.0 > /tmp/probe/http.log 2>&1 < /dev/null &
echo $! > /tmp/probe/pid
