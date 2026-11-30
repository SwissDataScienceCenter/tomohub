#!/bin/bash
# Serve the already generated M0 volume (no benchmark, no regeneration): the quick way to bring the browser test back.
OUT=${OUT:-/mydata/sdate/shared/tomohub/m0}
cd /myhome/tomohub/spike || exit 1
exec python tile_server.py --vol "$OUT/stress/vol.npy" --levels-dir "$OUT/stress" --nlevels 5 --port 8090 --host 0.0.0.0 --log "$OUT/tile_server_report.jsonl"
