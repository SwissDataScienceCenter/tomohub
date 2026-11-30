#!/bin/bash
cd /myhome/tomohub/spike && python io_parallel.py --nfs /mydata/sdate/shared/tomohub/m0/stress/vol.npy --local-dir /tmp/tomohub_iotest --out /mydata/sdate/shared/tomohub/m0/io_parallel.json > /mydata/sdate/shared/tomohub/m0/io_parallel.log 2>&1
