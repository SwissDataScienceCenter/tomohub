#!/bin/bash
cd /myhome/tomohub && python -m pip install --quiet scipy tifffile matplotlib h5py pillow aiohttp pytest 2>&1 | tail -1
python -m pytest -q -m gpu tests/test_gpu_backend.py 2>&1 | tail -15
python spike/pod_m4.py
