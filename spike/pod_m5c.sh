#!/bin/bash
# M5c on a GPU pod: the Ortho view and the Volume panel of file_4's r1 (256 x 2016 x 2016) and of the Fourier crop f1 through the EGL renderer; timings and pictures.
cd /myhome/tomohub && python -m pip install --quiet scipy tifffile matplotlib h5py pillow aiohttp vtk 2>&1 | tail -1
python spike/pod_m5c.py
