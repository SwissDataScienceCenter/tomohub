"""Pod check for M2: GPU tests, then a centre sweep on file_4 with both backends (time and agreement)."""
import json, sys, time
import numpy as np
from tomohub import centre, display, recon
from tomohub.scan import Scan
print("astra cuda:", recon.astra_available(), flush=True)
spec = json.load(open(sys.argv[1]))
scan = Scan(spec); row = 150
idx = scan.selected()[::2]
t = time.time(); counts = scan.read_many(idx, "counts", row_slice=row); print(f"read {len(idx)} views: {time.time() - t:.1f}s", flush=True)
sino = display.apply("attenuation", counts, scan.dark[row], scan.flat("mean")[row]); ang = scan.angles[idx]
out = {}
cs = np.arange(1004.0, 1015.01, 1.0)
for backend in ("astra_torch", "numpy"):
    for bn in (4, 2, 1):
        if backend == "numpy" and bn < 4:
            continue
        t = time.time(); r = centre.sweep_row(sino, ang, cs, bin=bn, backend=backend, n_mosaic=0); dt = time.time() - t
        out[f"{backend}_bin{bn}"] = {"best": r["best"], "seconds": round(dt, 1), "scores": [round(float(x), 5) for x in r["scores"]]}
        print(backend, "bin", bn, "best", round(r["best"], 3), f"{dt:.1f}s ({len(cs) + 9} reconstructions)", flush=True)
m = centre.mirror(scan); out["mirror"] = {"centre": m["centre"], "spread": m["spread_px"], "n_pairs": m["n_pairs"]}; print("mirror", out["mirror"])
json.dump(out, open(sys.argv[2], "w"), indent=1)
