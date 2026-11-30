import json, os, time
from tomohub.hub import Hub
out = "/mydata/sdate/shared/tomohub/m5c_pod"; os.makedirs(out, exist_ok=True)
h = Hub(workspace_root="/mydata/sdate/shared/tomohub/workspaces", scene_path="/tmp/scene_m5c.json", read_roots=["/"])
h.apply({"sources": {"scan": {"workspace": "file4"}}})
print("backend:", json.dumps(h.gl.backend()), flush=True)
h.apply({"panels": {"new:v": {"type": "viewer", "params": {"recon": "r1", "cursor": [128, 1000, 1160], "views": {"z": [4.0, 1160, 1000]},
                                                          "visible": {"z": [1000, 880, 1320, 1120], "y": [1000, 60, 1320, 200], "x": [880, 60, 1120, 200]}}},
                    "new:o": {"type": "ortho", "params": {"viewer": "p1"}}, "new:3": {"type": "volume3d", "params": {"recon": "r1"}},
                    "new:i": {"type": "volume3d", "params": {"recon": "r1", "mode": "iso"}}, "new:f": {"type": "volume3d", "params": {"recon": "f1"}}}})
for pid, name in (("p2", "ortho_r1"), ("p3", "volume_r1"), ("p4", "iso_r1"), ("p5", "volume_fourier_f1")):
    for k in range(3):
        t = time.time(); r = h.render_panel(pid, 900, 600); dt = time.time() - t
        print(f"{name} render {k}: {dt:.2f}s  info {r.info}", flush=True)
    open(f"{out}/{name}.png", "wb").write(r.png)
h.apply({"panels": {"p3": {"params": {"max_side": 1024}}}})
t = time.time(); r = h.render_panel("p3", 900, 600); print(f"volume_r1 max_side 1024: {time.time()-t:.2f}s info {r.info}", flush=True)
open(f"{out}/volume_r1_1024.png", "wb").write(r.png)
print(json.dumps(h.describe("p3")))
