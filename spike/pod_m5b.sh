#!/bin/bash
# the file_4 Fourier worker run directly in the foreground: exit code, peak memory, timing (the hub-started workers of pod_m5 died without a traceback)
cd /myhome/tomohub && python -m pip install --quiet scipy tifffile matplotlib h5py pillow aiohttp 2>&1 | tail -1
python - <<'PY'
import json, resource, subprocess, sys, time
R = "/mydata/sdate/shared/tomohub/workspaces/file4/recons"
for f in ("f3", "f4"):
    p = f"{R}/{f}/status.json"; s = json.load(open(p)); s.update(state="queued", error=None); json.dump(s, open(p, "w"))
    t = time.time()
    r = subprocess.run([sys.executable, "-m", "tomohub.fourier", f"{R}/{f}"], capture_output=True, text=True)
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(f"== {f}: exit {r.returncode}  {time.time()-t:.1f}s  peak RSS {ru.ru_maxrss/1e6:.1f} GB", flush=True)
    print((r.stdout + r.stderr)[-800:], flush=True)
    print(open(f"{R}/{f}/status.json").read()[:300], flush=True)
from tomohub.hub import Hub
h = Hub(workspace_root="/mydata/sdate/shared/tomohub/workspaces", scene_path="/tmp/scene_m5b.json", read_roots=["/"])
h.apply({"sources": {"scan": {"workspace": "file4"}}})
import numpy as np
a = np.load(f"{R}/f3/volume.npy", mmap_mode="r"); print("f3 shape", a.shape, "range of the centre slice", float(a[128].min()), float(a[128].max()))
PY
