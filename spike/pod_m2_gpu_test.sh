#!/bin/bash
cd /myhome/tomohub && python -m pip install --quiet pytest scipy tifffile matplotlib h5py pillow 2>&1 | tail -1
python -m pytest -m gpu -q -s tests/test_gpu_backend.py 2>&1 | tail -15
