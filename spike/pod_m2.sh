#!/bin/bash
cd /myhome/tomohub && python -m pip install --quiet pytest scipy tifffile matplotlib h5py pillow 2>&1 | tail -1
python -m pytest -m gpu -x -q -s tests/test_gpu_backend.py 2>&1 | tail -15
python spike/pod_m2.py /mydata/sdate/shared/tomohub/m2/file4_scan.json /mydata/sdate/shared/tomohub/m2_pod_file4.json
