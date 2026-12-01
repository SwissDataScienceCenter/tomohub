#!/usr/bin/env python3
"""Run demo steps 1-10 (DEMO_NOTES.md) against a TomoHub viewer: python3 run_demo_steps.py [ui_port] [mcp_port] [pause_s] [out_dir]
Uses the HTTP API of the page (apply, state, panel PNGs) and raw MCP JSON-RPC for the movie job."""
import json, sys, time, urllib.request

UI = int(sys.argv[1]) if len(sys.argv) > 1 else 8091
MCP = int(sys.argv[2]) if len(sys.argv) > 2 else 8776
PAUSE = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
OUT = sys.argv[4] if len(sys.argv) > 4 else "/tmp"
F = "/mydata/sdate/shared/tomohub/imports/hourglass_bottom_500us/"
FF = F + "full/"
RNG = [-0.0025, 0.0053]
ids = {}


def get(path, timeout=120):
    return urllib.request.urlopen(f"http://localhost:{UI}{path}", timeout=timeout).read()


def apply(patch, note):
    req = urllib.request.Request(f"http://localhost:{UI}/apply", json.dumps({"patch": patch, "note": note}).encode(), {"content-type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=120).read())
    if "code" in r:
        raise SystemExit(f"apply failed: {r}")
    return r.get("new_panels", {})


def render(pid, name, w=900, h=500):
    data = get(f"/panel/{pid}.png?w={w}&h={h}", timeout=280)
    open(f"{OUT}/{name}.png", "wb").write(data)
    print(f"   rendered {pid} -> {name}.png ({len(data)//1000} kB)", flush=True)


def step(n, text):
    print(f"\n== step {n}: {text}", flush=True)


def viewer(recon, row, col, w, label, against=None, display="a", cm="gray", rng=RNG, cb=True, rg="vol"):
    return {"type": "viewer", "grid": {"row": row, "col": col, "w": w, "h": 1},
            "params": {"recon": recon, "against": against, "display": display, "split": 0.5, "colormap": cm, "colorbar": cb, "range": rng, "crosshair": True},
            "link": {"cursor": "global", "zoom": "vol", "range": rg}, "label": label}


def mcp(tool, args):
    url = f"http://127.0.0.1:{MCP}/mcp"
    H = {"content-type": "application/json", "accept": "application/json, text/event-stream"}

    def post(b, sid=None):
        h = dict(H)
        if sid:
            h["mcp-session-id"] = sid
        r = urllib.request.urlopen(urllib.request.Request(url, json.dumps(b).encode(), h), timeout=180)
        return r.headers.get("mcp-session-id"), r.read().decode()
    sid, _ = post({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "op", "version": "0"}}})
    post({"jsonrpc": "2.0", "method": "notifications/initialized"}, sid)
    _, t = post({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": tool, "arguments": args}}, sid)
    for line in t.splitlines():
        if line.startswith("data:"):
            d = json.loads(line[5:])
            for c in d.get("result", {}).get("content", []):
                if c.get("type") == "text":
                    return json.loads(c["text"]).get("result", {})
    raise SystemExit(f"mcp {tool} gave no result: {t[:300]}")


# ---- 1. projections
step(1, "projections")
p = apply({"sources": {"scan": {"workspace": "hourglass_bottom_500us"}},
           "global": {"projection": 1000, "mode": "corrected", "flat": "leading", "cursor": None}, "layout": {"columns": 2},
           "panels": {"new:proj": {"type": "projection", "grid": {"row": 0, "col": 0, "w": 2, "h": 2},
                                   "params": {"colormap": "gray", "show_mask": False, "show_centre": True, "colorbar": True, "range": None},
                                   "label": "Projection 1000 of 2000 (views 0-3 excluded), 500 us exposure, transmission"}}}, "Demo 1: projections")
ids["proj"] = p["new:proj"]; render(ids["proj"], "s1_projection"); time.sleep(PAUSE)

# ---- 2. intensity vs angle
step(2, "intensity vs angle")
npz = F + "intensity_vs_angle.npz"
spec_all = {"type": "scatter", "title": "Mean counts per projection, band rows 272-528 (all 2000 views, raw)", "xlabel": "angle [deg]", "ylabel": "mean counts per pixel",
            "series": [{"label": "band mean", "x": {"npz": npz, "key": "theta"}, "y": {"npz": npz, "key": "band"}, "size": 4}]}
spec_first = {"type": "scatter", "title": "First 20 projections: view 0 low, views 1-3 high", "xlabel": "angle [deg]", "ylabel": "mean counts per pixel",
              "series": [{"label": "band mean", "x": {"npz": npz, "key": "theta_first"}, "y": {"npz": npz, "key": "band_first"}, "size": 30}]}
p = apply({"panels": {"new:ia": {"type": "plot", "grid": {"row": 2, "col": 0, "w": 1, "h": 1}, "params": {"spec": spec_all}, "label": "Intensity vs angle"},
                      "new:ib": {"type": "plot", "grid": {"row": 2, "col": 1, "w": 1, "h": 1}, "params": {"spec": spec_first}, "label": "First projections"}}}, "Demo 2: intensity vs angle")
ids["ia"], ids["ib"] = p["new:ia"], p["new:ib"]; render(ids["ia"], "s2_intensity_all"); render(ids["ib"], "s2_intensity_first"); time.sleep(PAUSE)

# ---- 3. FBP in the slice viewer
step(3, "FBP reconstruction in the slice viewer")
p = apply({"global": {"cursor": [232, 336, 336]},
           "panels": {"new:fbp": viewer("r9", 3, 0, 2, "FBP reconstruction (r9), 256 slices")}}, "Demo 3: FBP")
ids["fbp"] = p["new:fbp"]; render(ids["fbp"], "s3_fbp", 900, 800); time.sleep(PAUSE)

# ---- 4. Otsu mask of the FBP
step(4, "Otsu thresholding mask of the FBP")
p = apply({"panels": {"new:mask": viewer("r12", 4, 0, 2, "Otsu mask of the FBP volume (threshold 0.00104, inside the 0.40N disc)", rng=[0, 1], cb=False, rg="mask")}}, "Demo 4: FBP Otsu mask")
ids["mask"] = p["new:mask"]; render(ids["mask"], "s4_mask_fbp", 900, 800); time.sleep(PAUSE)

# ---- 5. denoiser (= Laine + RECODE, always): curtain FBP | denoised in the FBP panel
step(5, "denoiser (Laine + RECODE): curtain FBP | denoised in the FBP panel")
apply({"panels": {ids["fbp"]: {"label": "Curtain: FBP (left) | denoised, Laine + RECODE (right)", "params": {"recon": "r9", "against": "r11", "display": "curtain", "split": 0.5}}}}, "Demo 5: FBP vs denoiser")
render(ids["fbp"], "s5_curtain_fbp_denoised", 900, 800); time.sleep(PAUSE)

# ---- 6. mask comparison FBP vs denoised
step(6, "threshold comparison FBP vs Laine + RECODE")
apply({"panels": {ids["mask"]: {"label": "Otsu mask: FBP (left) | Laine + RECODE (right)", "params": {"recon": "r12", "against": "r14", "display": "curtain", "split": 0.5}}}}, "Demo 6")
render(ids["mask"], "s6_mask_curtain", 900, 800); time.sleep(PAUSE)

# ---- 7. size-coloured mask + histogram (full volume)
step(7, "grain-size coloured mask and histogram")
S = json.load(open(FF + "summary.json")); n, lr = S["native"], S["laine_halves+recode_photon"]
bins = list(range(16, 168, 6))
ser = lambda k, lab, s: {"label": "%s (n=%d, median %.0f um)" % (lab, s["n_grains_2d"], s["median_um"]), "y": {"npz": FF + "diam_%s.npz" % k, "key": "d"}, "bins": bins}
spec = {"type": "hist", "title": "Grain size on the full volume: Otsu + 2D watershed, all 256 slices (2.75 um/px)", "xlabel": "equivalent diameter [um]",
        "ylabel": "grain cross-sections (all slices)", "series": [ser("native", "FBP", n), ser("laine_halves+recode_photon", "Laine + RECODE", lr)]}
p = apply({"panels": {"new:gs": viewer("r15", 5, 0, 2, "Grain size [um]: FBP (left) | Laine + RECODE (right)", against="r17", display="curtain", cm="inferno", rng=[-20, 166], rg="gsize"),
                      "new:hist": {"type": "plot", "grid": {"row": 6, "col": 0, "w": 1, "h": 1}, "params": {"spec": spec}, "label": "Grain size histogram, full volume"}}}, "Demo 7")
ids["gs"], ids["hist"] = p["new:gs"], p["new:hist"]; render(ids["gs"], "s7_size_mask", 900, 800); render(ids["hist"], "s7_hist", 960, 720); time.sleep(PAUSE)

# ---- 8. 3D view, then orthoslices side by side
step(8, "3D view of the grain-size volume")
p = apply({"panels": {"new:v3": {"type": "volume3d", "grid": {"row": 7, "col": 0, "w": 1, "h": 1},
                                 "params": {"recon": "r17", "mode": "volume", "range": [0, 115], "colormap": "viridis", "opacity": 1.0, "threshold": 0.1, "background": "dark", "max_side": 512,
                                            "camera": {"azimuth": -35, "elevation": 25, "zoom": 1.0}},
                                 "link": {"camera": "cam"}, "label": "3D: grain size [um] (viridis: purple = small, yellow = large)"}}}, "Demo 8: 3D")
ids["v3"] = p["new:v3"]; render(ids["v3"], "s8_3d", 800, 650); time.sleep(PAUSE)
step("8b", "orthoslices next to the 3D view")
p = apply({"panels": {"new:o": {"type": "ortho", "grid": {"row": 7, "col": 1, "w": 1, "h": 1},
                                "params": {"viewer": None, "recon": "r17", "colormap": "viridis", "range": [0, 115], "background": "dark", "max_side": 512},
                                "link": {"camera": "cam", "cursor": "global"}, "label": "Orthoslices: grain size [um], same volume as the 3D view"}}}, "Demo 8b: ortho")
ids["o"] = p["new:o"]; render(ids["o"], "s8b_ortho", 800, 650); time.sleep(PAUSE)

# ---- 9. statistics panel
step(9, "3D grain statistics")
s = json.load(open(FF + "stats3d_laine_halves+recode_photon.json"))
lab = ("%d grains (3D watershed on Laine+RECODE mask)\n  complete: %d   cut by the region edge: %d\n  mean %.0f um   median %.0f um   mode ~%.0f um\n"
       "  std %.0f um (CV %.2f)   min-max %.0f-%.0f um\n  25-75%%: %.0f-%.0f um   10-90%%: %.0f-%.0f um\n  volume-weighted mean %.0f um   Sauter D32 %.0f um\n"
       "  %.0f%% of grains < 50 um, %.0f%% > 80 um\n  ~%.0f grains/mm3 in %.2f mm3, solid fraction ~63%%") % (
    s["n_total"], s["n_complete"], s["n_partial"], s["mean"], s["median"], s["mode_um"], s["std"], s["cv"], s["min"], s["max"], s["q25"], s["q75"], s["p10"], s["p90"],
    s["D43_vol_weighted_mean"], s["D32_sauter"], 100 * s["frac_below_50um"], 100 * s["frac_above_80um"], s["grains_per_mm3_all"], s["analysed_volume_mm3"])
spec = {"type": "hist", "title": "Grain statistics, full volume, 3D (equivalent sphere diameter, complete grains, 2.75 um/px)", "xlabel": "equivalent sphere diameter [um]", "ylabel": "grains",
        "series": [{"label": lab, "y": {"npz": FF + "diam3d_laine_halves+recode_photon.npz", "key": "d"}, "bins": list(range(30, 126, 4))}]}
p = apply({"panels": {"new:st": {"type": "plot", "grid": {"row": 6, "col": 1, "w": 1, "h": 1}, "params": {"spec": spec}, "label": "Grain statistics (3D)"}}}, "Demo 9: statistics")
ids["st"] = p["new:st"]; render(ids["st"], "s9_stats", 960, 720); time.sleep(PAUSE)

# ---- 10. flyover movie of the 3D view and the orthoslices, shown in a panel
step(10, "flyover (turntable) movie of the 3D view and orthoslices")
args = {"panels": [ids["v3"], ids["o"]], "sweep": {"kind": "turntable", "azimuth": [0, 360], "elevation": 25, "frames": 240}, "fps": 24, "format": "mp4"}
dry = mcp("run_job", {"kind": "movie", "params": dict(args, dry_run=True)}); print("   dry run:", {k: dry[k] for k in ("frames", "duration_seconds", "frame_size", "estimated_render_seconds")}, flush=True)
job = mcp("run_job", {"kind": "movie", "params": args}); mid = job["movie"]; print("   movie job", mid, flush=True)
while True:
    st = json.loads(get("/state"))
    m = [x for x in st["movies"] if x["id"] == mid]
    if m and m[0]["state"] in ("done", "failed", "error"):
        break
    time.sleep(5)
print("   movie", m[0]["state"], "in %.0f s" % m[0]["seconds"], flush=True)
if m[0]["state"] != "done":
    raise SystemExit(f"movie failed: {m[0]}")
p = apply({"panels": {"new:mv": {"type": "movie", "grid": {"row": 8, "col": 0, "w": 2, "h": 1}, "params": {"movie": mid, "loop": True, "autoplay": True},
                                 "label": "Flyover: 3D grain-size volume (left) and orthoslices (right)"}}}, "Demo 10: movie")
ids["mv"] = p["new:mv"]; render(ids["mv"], "s10_movie_panel", 900, 400)
st = json.loads(get("/state"))
print("\nDONE. panels:", {k: v["type"] for k, v in st["scene"]["panels"].items()}, "warnings:", st["warnings"], "movie file:", st["workspace"] + "/movies/" + mid + "/movie.mp4")
json.dump(ids, open(f"{OUT}/panel_ids.json", "w"))
