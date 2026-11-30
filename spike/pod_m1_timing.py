"""M1 timings on a real large Scan, run in a pod: open, one projection, range sample, one sinogram row (strided and full), frame statistics for all projections."""
import json, os, sys, time
sys.path.insert(0, "/myhome/tomohub/src")
from tomohub.hub import Hub

src = sys.argv[1]
out = sys.argv[2]
res = {"source": src}
ws = "/mydata/sdate/shared/tomohub/m1_timing_ws"
h = Hub(ws, read_roots=["/myhome/data", "/mydata", ws])
def T(name, fn):
    t = time.time(); r = fn(); res[name] = round(time.time() - t, 2); print(name, res[name], flush=True); json.dump(res, open(out, "w"), indent=1); return r
T("open_scan_propose_s", lambda: h.open_scan("m1t", path=src))
h.apply({"sources": {"scan": {"workspace": "m1t"}}, "panels": {"new:a": {"type": "projection"}, "new:b": {"type": "sinogram", "params": {"row": 1000, "projection_stride": 10}}, "new:c": {"type": "frame_stats"}}})
sc = h.scan
res["scan"] = {"n": sc.n, "shape": sc.shape, "GB_raw": round(sc.n * sc.shape[0] * sc.shape[1] * 2 / 1e9, 1)}
T("calibration_frames_mean_s", lambda: (sc.dark, sc.flat("mean")))
T("one_projection_cold_s", lambda: sc.image(700, "attenuation"))
T("range_sample_40_projections_s", lambda: h.resolve_range(None, sc, "attenuation", "mean"))
T("snapshot_projection_s", lambda: h.snapshot("p1", 800, 600))
T("sinogram_row_stride10_s", lambda: h.snapshot("p2", 800, 600))
def fs():
    h.snapshot("p3")
    while h.status()["jobs"]:
        time.sleep(2)
    return h.snapshot("p3")
T("frame_stats_all_projections_s", fs)
res["rss_gb"] = h.status()["process_rss_gb"]; json.dump(res, open(out, "w"), indent=1); print("done", flush=True)
