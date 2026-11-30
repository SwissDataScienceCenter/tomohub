"""M5a on a pod: Fourier volumes of file_4's reconstructions r1 (centre 1009.2) and r2 (1007.9) on the GPU, then the spectra / ring correlation of the pair."""
import json, time
from tomohub.hub import Hub
h = Hub(workspace_root="/mydata/sdate/shared/tomohub/workspaces", scene_path="/tmp/scene_m5.json", read_roots=["/"])
h.apply({"sources": {"scan": {"workspace": "file4"}}})
for rid in ("r1", "r2"):
    out = h.run_job("fourier", {"recon": rid}); jid = out["id"]; print("started", jid, json.dumps(out["estimate"]), flush=True)
    t = time.time()
    while True:
        p = h.jobs_info("poll", jid); print(f"{time.time() - t:6.1f}s {p['state']} backend={p.get('backend')}", flush=True)
        if p["state"] in ("done", "failed", "cancelled", "interrupted"):
            break
        time.sleep(5)
    print(p.get("error"), p.get("log_tail"), flush=True)
t = time.time()
a = h.analyze("spectrum", params={"recons": ["r1", "r2"], "slices": 16, "bins": 128})
print(f"spectrum analysis {time.time() - t:.1f}s")
print(json.dumps({r: {k: v for k, v in e.items() if k not in ("frequency", "power", "correlation")} for r, e in a["recons"].items()}, indent=1))
