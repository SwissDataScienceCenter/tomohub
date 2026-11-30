#!/bin/bash
cd /myhome/tomohub && python -m pip install --quiet pillow tifffile matplotlib scipy 2>&1 | tail -1
for f in file_4_extracted file_1_extracted; do
  python spike/pod_m1_timing.py /myhome/data/sdate/shared/compression_paper/$f /mydata/sdate/shared/tomohub/m1_timing_$f.json
done
