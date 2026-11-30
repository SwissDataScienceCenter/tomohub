"""M4 on a pod: re-project file_4's reconstructions r1 (centre 1009.2) and r2 (calibration 1007.9) on the GPU and compare the projection error."""
import json, time
from tomohub.hub import Hub
h = Hub(workspace_root="/mydata/sdate/shared/tomohub/workspaces", scene_path="/tmp/scene_m4.json", read_roots=["/"])
h.apply({"sources": {"scan": {"workspace": "file4"}}})
for rid in ("r1", "r2"):
    out = h.run_job("reproject", {"recon": rid, "force": True}); jid = out["id"]; print("started", jid, json.dumps(out["plan"]), flush=True)
    t = time.time()
    while True:
        p = h.jobs_info("poll", jid); print(f"{time.time() - t:6.1f}s {p['state']} {p['done_rows']}/{p['total_rows']}", flush=True)
        if p["state"] in ("done", "failed", "cancelled", "interrupted"):
            break
        time.sleep(10)
    print(json.dumps(p.get("summary")), p.get("error"), p.get("log_tail"), flush=True)
a = h.analyze("reprojection", params={"recon": "r1", "against": "r2"})
print(json.dumps({k: a[k] for k in ("overall", "used", "not_used", "rms_ratio_recon_over_against", "worst_projections", "worst_rows", "gain_range_over_views")}, indent=1))
print("r2:", json.dumps(a["against"]["overall"]))
