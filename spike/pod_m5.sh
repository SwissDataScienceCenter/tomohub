#!/bin/bash
cd /myhome/tomohub && python -m pip install --quiet scipy tifffile matplotlib h5py pillow aiohttp pytest 2>&1 | tail -1
python spike/pod_m5.py
