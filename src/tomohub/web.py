"""The browser side: a small aiohttp app. Projection panels are canvases fed with windowed 8-bit tiles (colormap applied in the browser from a
256-entry LUT); the other panels are server-rendered PNGs. M0 rules: one request in flight per panel, newest wins (ack-gated), reads off the event
loop, a stale request is dropped on the server before it reads anything."""
from __future__ import annotations

import asyncio
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from aiohttp import web
from matplotlib import colormaps

from . import __version__
from .errors import TomoHubError

PAGE = open(os.path.join(os.path.dirname(__file__), "page.html")).read().replace("{{version}}", __version__)
BRAND = {n: os.path.join(os.path.dirname(__file__), "brand", n) for n in ("psi-dark.svg", "psi-white.svg", "sdsc-white.png")}     # the logos of the header and footer


def make_app(hub) -> web.Application:
    tile_pool = ThreadPoolExecutor(2)       # raw-file reads for tiles
    png_pool = ThreadPoolExecutor(2)        # matplotlib renders (may start a background job)
    slow_pool = ThreadPoolExecutor(2)       # panels that read every projection or transform whole slices (sinogram, statistics, spectra, ...): they must never queue a slice scrub behind them
    SLOW_PANELS = {"sinogram", "frame_stats", "centre", "spectrum", "slice_error", "reproj"}
    ctl_pool = ThreadPoolExecutor(2)        # apply / state: never queue behind a slow read
    latest = {}
    loop_run = lambda pool, fn, *a: asyncio.get_running_loop().run_in_executor(pool, fn, *a)

    def err(e: TomoHubError):
        return web.json_response(e.to_dict(), status=400)

    async def index(_):
        return web.Response(text=PAGE, content_type="text/html")

    async def state(r):
        return web.json_response(await loop_run(ctl_pool, hub.status))

    async def brand(r):
        path = BRAND.get(r.match_info["name"])
        if path is None:
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "max-age=3600"})

    async def agent(_):
        return web.json_response(hub.agent_activity(), headers={"Cache-Control": "no-store"})          # answered on the event loop, never behind the hub lock: it must work while the agent holds it

    async def apply_(r):
        body = await r.json()
        try:
            res = await loop_run(ctl_pool, lambda: hub.apply(body["patch"], "user", body.get("note", "")))
        except TomoHubError as e:
            return err(e)
        return web.json_response(res)

    async def cancel_(r):
        """The job chip's cancel button: `key` is the job's entry in the Status."""
        body = await r.json()
        try:
            return web.json_response(await loop_run(ctl_pool, hub.cancel_job, body["key"]))
        except TomoHubError as e:
            return err(e)

    async def undo_(r):
        return web.json_response({"undone": await loop_run(ctl_pool, hub.undo, 1)})

    def _tile(pid, seq, i, mode, flat, rng):          # `pid` is (client id, panel): requests are ranked per page load, so two tabs with different clocks never starve each other
        if seq < latest.get(pid, 0):
            return None
        scan = hub.need_scan()
        lo, hi = hub.resolve_range(rng, scan, mode, flat)
        if seq < latest.get(pid, 0):
            return None
        u8 = hub.tile_u8(i, mode, flat, lo, hi)
        return u8, lo, hi, (i in set(scan.selected().tolist()))

    async def tile(r):
        q = r.query
        pid, seq = q["panel"], int(q["seq"])
        key = (q.get("cid", ""), pid)
        if len(latest) > 2000:
            latest.clear()
        latest[key] = max(latest.get(key, 0), seq)
        try:
            p = hub.panel(pid)
            g = hub.scene.state["global"]
            i, mode, flat = int(q.get("i", g["projection"])), q.get("mode", g["mode"]), q.get("flat", g["flat"])
            res = await loop_run(tile_pool, _tile, key, seq, i, mode, flat, p["params"]["range"])
        except TomoHubError as e:
            return err(e)
        if res is None:
            return web.Response(status=204)
        u8, lo, hi, selected = res
        return web.Response(body=u8.tobytes(), headers={"X-W": str(u8.shape[1]), "X-H": str(u8.shape[0]), "X-Lo": f"{lo:.6g}", "X-Hi": f"{hi:.6g}",
                                                        "X-Selected": "1" if selected else "0", "Cache-Control": "no-store", "Content-Type": "application/octet-stream"})

    async def lut(r):
        cm = colormaps[r.match_info["name"]]
        return web.Response(body=(cm(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8).tobytes(), headers={"Cache-Control": "max-age=3600"})

    async def panel_png(r):
        q = r.query
        try:
            override = {"index": int(q["index"])} if "index" in q else None            # a slider being dragged: this picture only, no Scene change
            if "cam" in q:                                                            # a 3D view being turned or moved: azimuth,elevation,zoom[,pan x,y,z] for this picture only
                az, el, zm, *pan = (float(x) for x in q["cam"].split(","))
                override = {"camera": {"azimuth": az, "elevation": max(-89.0, min(89.0, el)), "zoom": zm, **({"pan": pan[:3]} if len(pan) >= 3 else {})}}
            pool = slow_pool if hub.panel(r.match_info["pid"])["type"] in SLOW_PANELS else png_pool
            rd, _ = await loop_run(pool, hub.snapshot, r.match_info["pid"], int(q.get("w", 480)), int(q.get("h", 360)), q.get("line", "1") != "0", override)
        except TomoHubError as e:
            return err(e)
        return web.Response(body=rd.png, content_type="image/png", headers={"Cache-Control": "no-store", "X-Axes": json.dumps(rd.axes), "X-Range": json.dumps(rd.range), "X-Info": json.dumps(rd.info)})

    async def click(r):
        b = await r.json()
        try:
            patch = await loop_run(png_pool, hub.click, b["panel"], float(b["fx"]), float(b["fy"]))
            if patch:
                await loop_run(ctl_pool, lambda: hub.apply(patch, "user", "click"))
        except TomoHubError as e:
            return err(e)
        return web.json_response({"patch": patch})

    vol_pool = ThreadPoolExecutor(8, thread_name_prefix="vtile")

    async def vmeta(r):
        try:
            return web.json_response(await loop_run(ctl_pool, hub.volume_meta, r.query.get("recon") or None, r.query.get("against") or None, r.query.get("display", "a")))
        except TomoHubError as e:
            return err(e)

    async def vtile(r):
        q = r.query
        try:
            if q.get("display") == "diff":
                a = await loop_run(vol_pool, hub.tile_diff, q["recon"], q["against"], q["axis"], int(q["index"]), int(q["level"]), int(q["tx"]), int(q["ty"]))
            else:
                a = await loop_run(vol_pool, hub.tile, q["recon"], q["axis"], int(q["index"]), int(q["level"]), int(q["tx"]), int(q["ty"]))
        except TomoHubError as e:
            return err(e)
        return web.Response(body=a.astype("<u2").tobytes(), headers={"X-W": str(a.shape[1]), "X-H": str(a.shape[0]), "Cache-Control": "max-age=3600", "Content-Type": "application/octet-stream"})

    async def oplane(r):
        q = r.query
        try:
            a, k, qlo, qhi = await loop_run(vol_pool, hub.ortho_plane, q.get("recon") or None, q["axis"], int(q.get("index", 0)), int(q.get("maxside", 512)))
        except TomoHubError as e:
            return err(e)
        return web.Response(body=a.astype("<u2").tobytes(), headers={"X-W": str(a.shape[1]), "X-H": str(a.shape[0]), "X-Level": str(k), "X-Qlo": repr(qlo), "X-Qhi": repr(qhi),
                                                                     "Cache-Control": "no-store", "Content-Type": "application/octet-stream"})

    async def vol3d(r):
        q = r.query
        try:
            if "box" in q:                                      # finer detail: a block of one level
                k = int(q["level"])
                a, rid = await loop_run(vol_pool, hub.volume_block, q.get("recon") or None, k, [int(v) for v in q["box"].split(",")], float(q["lo"]), float(q["hi"]))
            else:
                a, k, rid = await loop_run(vol_pool, hub.volume_u8, q.get("recon") or None, int(q.get("maxside", 256)), float(q["lo"]) if "lo" in q else None, float(q["hi"]) if "hi" in q else None)
        except TomoHubError as e:
            return err(e)
        return web.Response(body=a.tobytes(), headers={"X-Shape": ",".join(map(str, a.shape)), "X-Level": str(k), "X-Recon": rid, "Cache-Control": "no-store", "Content-Type": "application/octet-stream"})

    async def clientlog(r):
        """The page reports its own JavaScript errors here, so that what a person sees break in their browser can be read from the server side (`<workspace>/client_errors.log`)."""
        try:
            body = (await r.text())[:4000]
            with open(os.path.join(hub.workspace_root, "client_errors.log"), "a") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {r.headers.get('User-Agent', '')[:120]}\n  {body}\n")
        except Exception:
            pass
        return web.Response(status=204)

    async def movie_file(r):
        try:
            path = await loop_run(ctl_pool, hub.movie_file, r.match_info["name"])
        except TomoHubError as e:
            return err(e)
        return web.FileResponse(path, headers={"Cache-Control": "no-store"})          # FileResponse answers Range requests: the browser can seek

    routes = [web.get("/movie/{name}", movie_file), web.post("/clientlog", clientlog), web.get("/oplane", oplane), web.get("/vol3d", vol3d), web.get("/vmeta", vmeta), web.get("/vtile", vtile), web.get("/", index), web.get("/state", state), web.get("/brand/{name}", brand), web.get("/agent", agent), web.post("/apply", apply_), web.post("/cancel", cancel_), web.post("/undo", undo_), web.get("/tile", tile),
              web.get("/lut/{name}", lut), web.get("/panel/{pid}.png", panel_png), web.post("/click", click)]
    app = web.Application()
    app.add_routes(routes)
    return app


def run(hub, host="127.0.0.1", port=8090, base_path=None):
    """RunAI's external URL does not strip its path prefix (M0): serve at / and also under `base_path` (default /$RUNAI_PROJECT/$RUNAI_JOB_NAME)."""
    app = make_app(hub)
    base = base_path or (f"/{os.environ['RUNAI_PROJECT']}/{os.environ['RUNAI_JOB_NAME']}" if os.environ.get("RUNAI_PROJECT") and os.environ.get("RUNAI_JOB_NAME") else None)
    if base:
        app.add_subapp(base, make_app(hub))

        async def slash(r):
            raise web.HTTPFound(base + "/")
        app.add_routes([web.get(base, slash)])
    web.run_app(app, host=host, port=port, print=lambda *_: None)
