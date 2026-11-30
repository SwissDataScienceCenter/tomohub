"""M3a on a pod: reconstruct file_4's row band with the committed centre through the Hub (worker subprocess, GPU), time it, and save slice pictures."""
import json, os, sys, time
from tomohub.hub import Hub
W = "/mydata/sdate/shared/tomohub/workspaces"
out = "/mydata/sdate/shared/tomohub/m3a"; os.makedirs(out, exist_ok=True)
h = Hub(workspace_root=W, scene_path="/tmp/scene_m3a.json", read_roots=["/"])
h.apply({"sources": {"scan": {"workspace": "file4"}}, "panels": {"new:z": {"type": "slice", "params": {"axis": "z"}}, "new:y": {"type": "slice", "params": {"axis": "y"}}}})
print("centre", h.scan.spec["rotation_centre"], flush=True)
dry = h.run_job("reconstruct", {"rows": [22, 278], "dry_run": True}); print(json.dumps(dry["estimate"]), flush=True)
t = time.time(); job = h.run_job("reconstruct", {"rows": [22, 278]}); rid = job["id"]; print("started", rid, flush=True)
while True:
    p = h.jobs_info("poll", rid)
    print(f"{time.time() - t:6.1f}s {p['state']} {p['done_rows']}/{p['total_rows']}", flush=True)
    if p["state"] in ("done", "failed", "cancelled", "interrupted"):
        break
    time.sleep(10)
print(json.dumps(p, default=str)[:600], flush=True)
if p["state"] == "done":
    for pid in ("p1", "p2"):
        r, _ = h.snapshot(pid, 900, 700)
        open(f"{out}/{rid}_{pid}.png", "wb").write(r.png)
    print("saved pictures", flush=True)
