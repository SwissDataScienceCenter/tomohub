#!/bin/bash
cd /myhome/tomohub/spike && python -c "import json,gpu_check;print(json.dumps(gpu_check.render_all(),indent=1))" > /mydata/sdate/shared/tomohub/m0/render2.log 2>&1
