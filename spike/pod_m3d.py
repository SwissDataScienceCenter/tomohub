"""M3d on a pod: a second Reconstruction of file_4's band with the calibration centre 1007.9 (r1 used 1009.2), same rows, for the viewer's comparison."""
import json, time
from tomohub.hub import Hub
h = Hub(workspace_root="/mydata/sdate/shared/tomohub/workspaces", scene_path="/tmp/scene_m3d.json", read_roots=["/"])
h.apply({"sources": {"scan": {"workspace": "file4"}}})
job = h.run_job("reconstruct", {"rows": [22, 278], "centre": 1007.9}); rid = job["id"]; print("started", rid, json.dumps(job["estimate"]), flush=True)
t = time.time()
while True:
    p = h.jobs_info("poll", rid); print(f"{time.time() - t:6.1f}s {p['state']} {p['done_rows']}/{p['total_rows']}", flush=True)
    if p["state"] in ("done", "failed", "cancelled", "interrupted"):
        break
    time.sleep(10)
# the reconstruction worker builds the pyramid right after it finishes: wait for it
import os
pj = f"/mydata/sdate/shared/tomohub/workspaces/file4/recons/{rid}/pyramid/pyramid.json"
for _ in range(60):
    m = json.load(open(pj)) if os.path.exists(pj) else {}
    print("pyramid", m.get("state"), flush=True)
    if m.get("state") in ("done", "failed"):
        break
    time.sleep(5)
