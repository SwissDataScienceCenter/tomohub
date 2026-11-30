#!/bin/bash
# M0 inside the pod: environment + GPU/ASTRA/render check, the stress-size I/O benchmark, then the tile server (stays up for the link tests).
# Results: $OUT/{gpu_check.json,io_stress.json,tile_server_report.jsonl}
OUT=${OUT:-/mydata/sdate/shared/tomohub/m0}
SHAPE=${SHAPE:-1000,2000,2000}
mkdir -p "$OUT/stress"
cd /myhome/tomohub/spike || exit 1

echo "[m0] gpu_check"; python gpu_check.py > "$OUT/gpu_check.json" 2> "$OUT/gpu_check.err"; cat "$OUT/gpu_check.json" | head -60
echo "[m0] mounts"; df -h /mydata/sdate/shared /myhome /root /tmp 2>&1 | tee "$OUT/df.txt"
echo "[m0] io_bench $SHAPE"; python io_bench.py --dir "$OUT/stress" --shape "$SHAPE" --levels 5 --budget 30 --keep > "$OUT/io_stress.json" 2> "$OUT/io_stress.err"; tail -40 "$OUT/io_stress.err"
echo "[m0] tile server on 0.0.0.0:8090"
exec python tile_server.py --vol "$OUT/stress/vol.npy" --levels-dir "$OUT/stress" --nlevels 5 --port 8090 --host 0.0.0.0 --log "$OUT/tile_server_report.jsonl"
