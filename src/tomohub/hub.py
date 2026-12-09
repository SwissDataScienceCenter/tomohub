"""The Hub: everything the agent and the browser share, without any transport. One Scene (the view), one Scan with its Workspace (the data and
the decisions about it), renderers, caches, background jobs. The MCP server and the web server are thin wrappers around it.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import centre, detmask, display, fourier, gl3d, importvol, movie as movie_mod, pyramid, recipe as recipe_mod, recon, recons, render, reproject, selection, stats
from .errors import TomoHubError
from .paths import PathGuard
from .scan import Scan, angles_from, new_spec, no_projections, propose_tiff_folder, volume_only_spec
from .scene import FLATS, MODES, PANEL_SPECS, Scene, clean_params, schema_text
from .workspace import DEFAULT_ROOT, Workspace

SCAN_KEYS = {"angles", "geometry", "pixel_size_um", "detector_mask", "selection", "rotation_centre", "notes", "confirmed"}
LOG_DEPTH = 50
RANGE_SAMPLE = 40
SINO_CACHE = 6
_TEST_READ_DELAY = float(os.environ.get("TOMOHUB_TEST_READ_DELAY_MS", "0")) / 1000.0


def rss_gb() -> float:
    try:
        with open("/proc/self/statm") as f:
            return round(int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9, 2)
    except Exception:
        return float("nan")


COMPARE_DISPLAYS = ("diff", "curtain", "blink", "checker")
PROJECTION_PANELS = ("projection", "sinogram", "frame_stats", "reproj", "centre")     # panels that need the measured projections (a Reconstruction-only Workspace has none)
PROJECTION_ANALYSES = ("outlier_frames", "hot_pixels", "flat_report", "rotation_centre", "reprojection")


class Hub:
    def __init__(self, workspace_root=None, scene_path=None, read_roots=("/",), tmp_dir=None):
        self.workspace_root = workspace_root or DEFAULT_ROOT
        os.makedirs(self.workspace_root, exist_ok=True)
        self.guard = PathGuard(read_roots, [self.workspace_root])
        self.tmp_dir = tmp_dir
        self.lock = threading.RLock()
        self._scans: dict = {}          # workspace name -> (mtime, Scan)
        self._cache: dict = {}          # bounded derived data, keyed by scan token
        self.jobs: dict = {}
        self.procs: dict = {}           # (workspace root, recon id) -> worker Popen; (root, id, 'pyramid') for pyramid builders
        self._xc_tried: dict = {}       # (workspace root, recon id) -> the version of the volume whose x copy was last started
        self._levels: dict = {}         # (root, id) -> (pyramid.json mtime, meta, {level: memmap})
        self.warnings: list = []
        self._agent_calls: dict = {}    # token -> (tool, edits?, started): the agent's tool calls that are running now (the page shows them; no hub lock is taken to read them)
        self._agent_mutex = threading.Lock()
        self._agent_seq = 0
        self.gl = gl3d.Renderer()        # the 3D renderer worker (started on first use)
        self.scene = Scene(scene_path, limits_for=self._limits_for)
        if self.scene.restore_warning:
            self.warnings.append(self.scene.restore_warning)

    # ------------------------------------------------------------------ what the agent is doing now (shown by the page)
    def agent_begin(self, tool: str, edits: bool) -> int:
        with self._agent_mutex:
            self._agent_seq += 1
            self._agent_calls[self._agent_seq] = (tool, bool(edits), time.time())
            return self._agent_seq

    def agent_end(self, token: int) -> None:
        with self._agent_mutex:
            self._agent_calls.pop(token, None)

    def agent_activity(self) -> dict:
        """{busy, editing, tool, seconds}: `editing` while a call that changes things runs (the page then refuses the person's edits, so the two never edit at once)."""
        with self._agent_mutex:
            calls = sorted(self._agent_calls.values(), key=lambda c: c[2])
        if not calls:
            return {"busy": False, "editing": False, "tool": None, "seconds": 0.0, "calls": 0}
        shown = next((c for c in calls if c[1]), calls[0])
        return {"busy": True, "editing": any(c[1] for c in calls), "tool": shown[0], "seconds": round(time.time() - min(c[2] for c in calls), 1), "calls": len(calls)}

    # ------------------------------------------------------------------ scan access
    def _check_name(self, name):
        if "/" in name or name.startswith("."):
            raise TomoHubError("bad_name", f"workspace name {name!r} must be a plain name", "workspace", "e.g. file_4")

    def _ws(self, name) -> Workspace:
        self._check_name(name)
        return Workspace(name, self.workspace_root)

    def _scan_named(self, name) -> Scan:
        ws = self._ws(name)
        if not ws.exists():
            raise TomoHubError("no_workspace", f"no workspace {name!r}", "sources.scan.workspace", "create it first with open_scan(workspace, path)")
        mt = os.stat(ws.scan_json).st_mtime_ns
        hit = self._scans.get(name)
        if hit and hit[0] == mt:
            return hit[1]
        spec = ws.load_spec()
        scan = Scan(spec)
        scan.workspace = ws
        self._scans[name] = (mt, scan)
        return scan

    def _limits_for(self, sources) -> dict:
        s = (sources or {}).get("scan")
        if not s:
            return {}
        scan = self._scan_named(s["workspace"])
        return {"n_projections": scan.n, "detector_shape": list(scan.shape)}

    @property
    def scan(self) -> Scan | None:
        s = self.scene.state["sources"]["scan"]
        return self._scan_named(s["workspace"]) if s else None

    def need_scan(self, projections: bool = False) -> Scan:
        """The open Scan. `projections=True` is for what needs the measured projections: a Reconstruction-only Workspace refuses it with a clear error."""
        sc = self.scan
        if sc is None:
            raise TomoHubError("no_scan", "no Scan is loaded", "sources.scan", 'open_scan(...) then apply {"sources": {"scan": {"workspace": NAME}}}')
        if projections and sc.n == 0:
            raise no_projections(sc.spec.get("name"))
        return sc

    def token(self, scan: Scan) -> str:
        """Changes whenever anything that alters what an image looks like changes."""
        raw = json.dumps([scan.spec["source"], scan.spec.get("detector_mask")], sort_keys=True, default=str)
        return hashlib.sha1(raw.encode()).hexdigest()[:12]

    def _bounded(self, key, make, cap=SINO_CACHE):
        with self.lock:
            if key in self._cache:
                return self._cache[key]
        val = make()
        with self.lock:
            self._cache[key] = val
            while len(self._cache) > 40:
                self._cache.pop(next(iter(self._cache)))
        return val

    # ------------------------------------------------------------------ opening and editing a Scan
    def open_scan(self, workspace: str, path: str | None = None, spec: dict | None = None) -> dict:
        """Create or reopen a Workspace. From `path` (a TIFF folder with a log) a scan.json is *proposed* with its evidence; or give `spec`
        yourself. A proposal is marked `proposed: true` until confirmed with scan_edit({"confirmed": true})."""
        with self.lock:
            ws = self._ws(workspace)
            if ws.exists() and path is None and spec is None:
                return {"workspace": workspace, "created": False, "scan": self._scan_named(workspace).summary()}
            if spec is None:
                p = self.guard.check(path)
                if not p.is_dir():
                    raise TomoHubError("not_a_folder", f"{p} is not a folder", "path", "give a folder of TIFFs; for HDF5 pass a spec with source.kind 'hdf5'")
                spec = propose_tiff_folder(str(p))
            else:
                spec = copy.deepcopy(spec)
                src = spec.get("source") or {}
                if "path" in src:
                    self.guard.check(src["path"])
                spec = {**new_spec(spec.get("name", workspace), src), **spec}
            Scan(spec)   # validates: Reader opens, ranges fit
            spec["name"] = workspace
            ws.save_spec(spec)
            self._scans.pop(workspace, None)
            return {"workspace": workspace, "created": True, "proposed": bool(spec.get("proposed")), "evidence": spec.get("evidence", []),
                    "scan": self._scan_named(workspace).summary(),
                    "next": 'review the layout, then scan_edit({"confirmed": true}) and apply {"sources": {"scan": {"workspace": "%s"}}}' % workspace}

    def import_volume(self, workspace: str, path: str, dataset: str | None = None, link: bool = False, dry_run: bool = False) -> dict:
        """Reconstruction-only work: bring an existing volume into Workspace `workspace` as an `imported` Volume (id r<k>, shown and compared like any Reconstruction). A Workspace
        that does not exist is created with no projections (nothing can be reconstructed or re-projected in it); in an existing one the volume is one more Volume beside the
        Reconstructions. path: .npy (3D), .h5/.hdf5 (+ dataset), a multi-page .tif/.tiff, or a folder of TIFF slices; axis 0 is the axial z. link: symlink a float32 C-order .npy
        instead of copying it. The copy runs in a worker process (jobs(poll, id)); the viewer is not blocked."""
        if not isinstance(path, str):
            raise TomoHubError("bad_path", "path must be a string", "path", "an absolute path to a .npy / .h5 / .tif file or a TIFF folder")
        with self.lock:
            p = self.guard.check(path)
            info = importvol.inspect(str(p), dataset)
            self._check_name(workspace)
            exists = os.path.exists(os.path.join(self.workspace_root, workspace, "scan.json"))      # (constructing a Workspace creates its folder)
            est = {**info, "copy_gb": 0.0 if link else info["size_gb"]}
            if dry_run:
                return {"dry_run": True, "workspace": workspace, "creates_workspace": not exists, "volume": est}
            ws = self._ws(workspace)
            created = not exists
            if created:
                ws.save_spec(volume_only_spec(workspace))
                self._scans.pop(workspace, None)
            rid = recons.new_id(ws.root)
            rdir = recons.recon_dir(ws.root, rid)
            recons.write_json(os.path.join(rdir, "recipe.json"), {"kind": "imported", "source": str(p), "dataset": dataset, "link": bool(link), "dtype": "float32"})
            recons.write_json(os.path.join(rdir, "status.json"), {"state": "queued", "created": time.time(), "done_rows": 0, "total_rows": info["shape"][0]})
            log = open(os.path.join(rdir, "worker.log"), "a")
            self.procs[(ws.root, rid)] = subprocess.Popen([sys.executable, "-m", "tomohub.importvol", rdir], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            opened = self.scene.state["sources"]["scan"] is None
            if opened:                                              # nothing is open yet: open this Workspace so the job can be watched (jobs poll) and the volume shown
                self.apply({"sources": {"scan": {"workspace": workspace}}}, "agent", f"import_volume {workspace}")
            nxt = f"jobs(action='poll', id='{rid}'); then apply {{panels: {{'new:v': {{type: 'viewer', params: {{recon: '{rid}'}}}}}}}}"
            if not opened and self.scene.state["sources"]["scan"]["workspace"] != workspace:
                nxt = f'apply {{"sources": {{"scan": {{"workspace": "{workspace}"}}}}}} to open it; ' + nxt
            return {"workspace": workspace, "created_workspace": created, "opened": opened, "id": rid, "state": "running", "volume": est, "next": nxt}

    def scan_edit(self, patch: dict, author="agent", note="") -> dict:
        """A merge-patch on the Scan's analysis state in scan.json: selection (list of clauses, replaced as a whole), detector_mask, angles, geometry,
        pixel_size_um, rotation_centre, notes, confirmed. Validated against the Scan before anything is written; every edit is logged and the previous
        version is kept in the Workspace's `history/`."""
        from .scene import merge_patch
        with self.lock:
            scan = self.need_scan()
            bad = set(patch) - SCAN_KEYS
            if bad:
                raise TomoHubError("unknown_key", f"cannot edit {sorted(bad)}", sorted(bad)[0], f"editable: {sorted(SCAN_KEYS)}")
            old = scan.spec
            new = merge_patch(old, {k: v for k, v in patch.items() if k != "confirmed"})
            if patch.get("confirmed") is True:
                new.pop("proposed", None)
            probe = Scan(new)           # re-opens the Reader; builds the mask and resolves the Selection, raising structured errors
            probe.detector_mask, probe.selected(), angles_from(new, probe.n)
            centre.check_rotation_centre(new.get("rotation_centre"), probe.shape[1])
            changed = [k for k in SCAN_KEYS if old.get(k) != new.get(k)] + (["confirmed"] if old.get("proposed") and not new.get("proposed") else [])
            if changed:
                ws = scan.workspace
                os.makedirs(os.path.join(ws.root, "history"), exist_ok=True)
                with open(os.path.join(ws.root, "history", f"scan_{int(time.time() * 1000)}.json"), "w") as f:
                    json.dump(old, f)
                new["log"] = (old.get("log", []) + [{"time": time.time(), "author": author, "note": note, "changed": changed}])[-LOG_DEPTH:]
                ws.save_spec(new)
                self._scans.pop(self.scene.state["sources"]["scan"]["workspace"], None)
            s = self.need_scan()
            return {"changed": changed, "scan": s.summary()}

    # ------------------------------------------------------------------ analysis proposals (never change anything)
    def analyze(self, what: str, **kw) -> dict:
        scan = self.need_scan(projections=what in PROJECTION_ANALYSES)
        if what == "outlier_frames":
            mode = kw.get("mode", "counts")
            fs = self._frame_stats_now(scan, mode)
            key = kw.get("key", "mean")
            return {**stats.outlier_frames(fs, key, kw.get("k", 5.0)), "mode": mode, "note": "a proposal; nothing was excluded"}
        if what == "hot_pixels":
            h = stats.hot_pixels(scan, n=kw.get("n", RANGE_SAMPLE), k=kw.get("k", 6.0))
            return {**h, "note": "candidates from the per-pixel median over evenly spaced projections; look before masking (real features can be flagged)"}
        if what == "flat_report":
            return scan.flat_report()
        if what == "rotation_centre":
            return self._analyze_centre(scan, kw.get("params") or {})
        if what == "compare_recons":
            return self._compare_recons(scan, kw.get("params") or {})
        if what == "reprojection":
            return self._analyze_reprojection(scan, kw.get("params") or {})
        if what == "spectrum":
            return self._analyze_spectrum(scan, kw.get("params") or {})
        raise TomoHubError("bad_analysis", f"unknown analysis {what!r}", "what", "use outlier_frames, hot_pixels, flat_report, rotation_centre, compare_recons, reprojection or spectrum")

    # ------------------------------------------------------------------ reconstruction jobs (worker processes)
    def run_job(self, kind: str, params: dict | None = None) -> dict:
        """kind = reconstruct (params: the Recipe; plus dry_run, force_cpu, resume = an interrupted id). Starts a worker process and returns at once with the
        id, the resolved Recipe (without the projection list) and what it costs; watch it with `jobs`."""
        params = dict(params or {})
        if kind == "reproject":
            return self._run_reproject(params)
        if kind == "fourier":
            return self._run_fourier(params)
        if kind == "movie":
            return self._run_movie(params)
        if kind != "reconstruct":
            raise TomoHubError("bad_job", f"unknown job kind {kind!r}", "kind", "use reconstruct, reproject, fourier or movie")
        dry, force_cpu, resume = params.pop("dry_run", False), params.pop("force_cpu", False), params.pop("resume", None)
        with self.lock:
            scan = self.need_scan(projections=True)
            ws = scan.workspace.root
            if resume:
                rdir = recons.recon_dir(ws, resume)
                saved = recons.read_json(os.path.join(rdir, "recipe.json"))
                if saved is None:
                    raise TomoHubError("no_recon", f"no Reconstruction {resume!r}", "resume", f"ids: {[r['id'] for r in recons.list_recons(ws)]}")
                if saved.get("kind", "reconstruct") != "reconstruct":
                    raise TomoHubError("not_resumable", f"{resume} is a {saved['kind']} volume; those are computed in one piece", "resume", "start a new fourier job")
                if recons.read_status(ws, resume).get("state") == "done":
                    raise TomoHubError("already_done", f"{resume} is finished", "resume", "start a new job instead")
                old = self.procs.get((ws, resume))
                if old is not None and old.poll() is None:
                    if recons.read_status(ws, resume).get("state") in ("cancelled", "failed", "interrupted"):
                        try:
                            old.wait(timeout=5)                       # it has said it is finished and is exiting
                        except subprocess.TimeoutExpired:
                            pass
                    if old.poll() is None:
                        raise TomoHubError("already_running", f"{resume} is still running", "resume", "cancel it first")
                full = saved
            else:
                full = recipe_mod.resolve(scan, params)
            backend = full["backend"] if full["backend"] != "auto" else ("astra_torch" if recon.astra_available() else "numpy")
            est = recipe_mod.estimate(full, backend)
            if backend == "numpy" and est["cpu_seconds"] > recipe_mod.CPU_REFUSE_SECONDS and not force_cpu:
                raise TomoHubError("too_heavy_for_cpu", f"the numpy reference would take about {est['cpu_seconds'] // 60} minutes ({est})", "backend",
                                   "run the viewer on the GPU pod, reduce rows/bin, or pass force_cpu: true")
            shown = {k: v for k, v in full.items() if k != "views"}
            if dry:
                return {"dry_run": True, "recipe": shown, "estimate": est}
            if resume:
                rid = resume
                try:
                    os.remove(os.path.join(rdir, "cancel"))
                except OSError:
                    pass
                st = recons.read_status(ws, rid)
                st.update(state="queued", error=None)                  # the stale cancelled/interrupted state must not be read as the new run's
                recons.write_json(os.path.join(rdir, "status.json"), st)
            else:
                rid = recons.new_id(ws)
                rdir = recons.recon_dir(ws, rid)
                recons.write_json(os.path.join(rdir, "recipe.json"), full)
                recons.write_json(os.path.join(rdir, "scan.json"), scan.spec)
                recons.write_json(os.path.join(rdir, "status.json"), {"state": "queued", "created": time.time(), "done_rows": 0, "done_blocks": []})
            log = open(os.path.join(rdir, "worker.log"), "a")
            self.procs[(ws, rid)] = subprocess.Popen([sys.executable, "-m", "tomohub.worker", rdir], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            return {"id": rid, "state": "running", "recipe": shown, "estimate": est, "next": f"jobs(action='poll', id='{rid}'); view with a slice panel: apply {{panels: {{'new:s': {{type: 'slice', params: {{recon: '{rid}'}}}}}}}}"}

    # ------------------------------------------------------------------ movies (M6)
    MOVIE_PARAMS = {"panels": None, "panel": None, "sweep": None, "fps": None, "size": None, "format": "mp4", "downsample": "nearest", "full_res": False, "dry_run": False, "force": False}
    MAX_FRAME_SIDE = 8192

    def _run_movie(self, params: dict) -> dict:
        """run_job kind movie: render panels frame by frame while one thing sweeps (movie.py). params: panels [ids] (or panel), sweep {kind: projections|slices|turntable, ...},
        fps (default 25; 30 for a turntable), size [w, h] of each panel (default 640 x 480), format mp4|gif (mp4 needs ffmpeg, else a GIF is made),
        downsample nearest|average (how an image with more pixels than its panel is reduced: one source pixel per screen pixel keeps the noise, area averaging reduces it), full_res (draw
        projections, sinograms and Slice viewer planes at one screen pixel per data pixel instead of `size`: big frames, up to 8192 pixels on a side), dry_run, force (more than 4000 frames)."""
        bad = set(params) - set(self.MOVIE_PARAMS)
        if bad:
            raise TomoHubError("unknown_parameter", f"unknown movie parameters {sorted(bad)}", "params", f"use {sorted(self.MOVIE_PARAMS)}")
        prm = {**self.MOVIE_PARAMS, **params}
        ids = prm["panels"] or ([prm["panel"]] if prm["panel"] else [])
        if not ids or not isinstance(ids, list):
            raise TomoHubError("invalid_value", "a movie needs panels: [ids] (or panel: id)", "panels", f"panels now: {sorted(self.scene.state['panels'])}")
        if not isinstance(prm["sweep"], dict):
            raise TomoHubError("invalid_value", "a movie needs a sweep", "sweep", f'e.g. {{"kind": "projections", "step": 4}}; kinds: {list(movie_mod.SWEEPS)}')
        if prm["format"] not in ("mp4", "gif"):
            raise TomoHubError("bad_value", f"format {prm['format']!r}", "format", "use mp4 or gif")
        if prm["downsample"] not in ("nearest", "average"):
            raise TomoHubError("bad_value", f"downsample {prm['downsample']!r}", "downsample", "use nearest (one source pixel, keeps the noise) or average (area average)")
        size = list(prm["size"] or movie_mod.DEFAULT_SIZE)
        if len(size) != 2 or not all(isinstance(v, int) and 64 <= v <= 1600 for v in size):
            raise TomoHubError("bad_size", f"size {size}", "size", "[width, height] of each panel, 64..1600")
        with self.lock:
            scan = self.need_scan()
            ws = scan.workspace.root
            panels = {}
            for pid in ids:
                p = self.scene.state["panels"].get(pid)
                if p is None:
                    raise TomoHubError("no_panel", f"no panel {pid!r}", "panels", f"panels: {sorted(self.scene.state['panels'])}")
                if p["type"] in ("movie", "plot"):
                    raise TomoHubError("bad_panel", f"a {p['type']} panel cannot be filmed", "panels", "use a panel that draws data: projection, sinogram, viewer, ortho, volume3d, ...")
                if p["type"] in PROJECTION_PANELS and scan.n == 0:
                    raise no_projections(scan.spec.get("name"))
                panels[pid] = p
            if scan.n == 0 and (prm["sweep"] or {}).get("kind") == "projections":
                raise no_projections(scan.spec.get("name"))
            shapes = {}
            for pid, p in panels.items():
                if p["type"] in ("viewer", "ortho"):
                    src = self.scene.state["panels"].get((p["params"].get("viewer") if p["type"] == "ortho" else None) or pid)
                    _, vol, _ = self._volume_for(scan, src["params"].get("recon") if src else p["params"].get("recon"))
                    if vol is not None:
                        shapes[pid] = tuple(vol.shape)
            for pid in [i for i, p in panels.items() if p["type"] in ("viewer", "ortho") and i not in shapes]:
                raise TomoHubError("no_recon", f"{pid} shows no finished volume yet", "panels", "run a reconstruction first")
            sizes = {pid: list(size) for pid in ids}
            if prm["full_res"]:                                      # one screen pixel per data pixel where that is meaningful (3D panels keep `size`)
                H, W = scan.shape[0], scan.shape[1]
                for pid, p in panels.items():
                    if p["type"] == "projection":
                        sizes[pid] = [round(W / 0.84), round(H / 0.88)]
                    elif p["type"] == "sinogram":
                        sizes[pid] = [round(W / 0.76), round(len(range(0, scan.n, p["params"]["projection_stride"])) / 0.80)]
                    elif p["type"] == "viewer":
                        sizes[pid] = [shapes[pid][2] + 84, size[1]]
                if sum(v[0] for v in sizes.values()) > self.MAX_FRAME_SIDE or max(v[1] for v in sizes.values()) > self.MAX_FRAME_SIDE:
                    raise TomoHubError("frame_too_big", f"full-resolution frames would be {sum(v[0] for v in sizes.values())} x {max(v[1] for v in sizes.values())} pixels (limit {self.MAX_FRAME_SIDE})", "full_res",
                                       "film fewer panels at once, or drop full_res and give a size")
            sweep = dict(prm["sweep"])
            patches = movie_mod.plan(sweep, panels, scan.n, shapes)
            if len(patches) > movie_mod.MAX_FRAMES and not prm["force"]:
                raise TomoHubError("too_many_frames", f"{len(patches)} frames (limit {movie_mod.MAX_FRAMES})", "sweep", "use a bigger step, fewer frames, or force: true")
            fps = int(prm["fps"] or (30 if sweep["kind"] == "turntable" else 25))
            ffmpeg = movie_mod.find_ffmpeg()
            fmt = "mp4" if prm["format"] == "mp4" and ffmpeg else "gif"
            if prm["dry_run"]:
                from PIL import Image
                import io
                t = time.time()
                old = render.RESAMPLE
                render.RESAMPLE = prm["downsample"]
                try:
                    ims = [Image.open(io.BytesIO(self.render_panel(pid, sizes[pid][0], sizes[pid][1], True).png)) for pid in ids]
                finally:
                    render.RESAMPLE = old
                per = time.time() - t
                fsz = [sum(i.size[0] for i in ims), max(i.size[1] for i in ims)]
                fsz = [v + v % 2 for v in fsz]                         # even sides, as the movie's frames are
                return {"dry_run": True, "frames": len(patches), "fps": fps, "duration_seconds": round(len(patches) / fps, 1), "format": fmt, "ffmpeg": ffmpeg, "downsample": prm["downsample"],
                        "seconds_per_frame_measured": round(per, 2), "estimated_render_seconds": int(per * len(patches) * 1.1), "frame_size": fsz,
                        "warning": f"frames of {fsz[0]} x {fsz[1]} pixels exceed {self.MAX_FRAME_SIDE}: ffmpeg will refuse them" if max(fsz) > self.MAX_FRAME_SIDE else None}
            mid = movie_mod.new_id(ws)
            mdir = movie_mod.movie_dir(ws, mid)
            movie_mod.write_json(os.path.join(mdir, "scene.json"), self.scene.state)            # the movie renders from a private copy: the Scene on screen is never touched
            movie_mod.write_json(os.path.join(mdir, "request.json"), {"workspace_root": self.workspace_root, "panels": ids, "sweep": sweep, "fps": fps, "size": size, "sizes": sizes, "downsample": prm["downsample"], "full_res": bool(prm["full_res"]), "format": fmt,
                                                                      "n_frames": len(patches), "patches": patches})
            movie_mod.write_json(os.path.join(mdir, "status.json"), {"state": "queued", "created": time.time(), "done": 0, "format": fmt})
            log = open(os.path.join(mdir, "worker.log"), "a")
            self.procs[(ws, mid, "movie")] = subprocess.Popen([sys.executable, "-m", "tomohub.movie", mdir], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            return {"id": f"movie:{mid}", "movie": mid, "frames": len(patches), "fps": fps, "format": fmt, "duration_seconds": round(len(patches) / fps, 1),
                    "next": f"jobs(action='poll', id='movie:{mid}'); then show it: apply {{panels: {{'new:m': {{type: 'movie', params: {{movie: '{mid}'}}}}}}}}"}

    def _reap_movies(self, ws):
        for key, p in list(self.procs.items()):
            if len(key) == 3 and key[2] == "movie" and key[0] == ws and p.poll() is not None:
                mdir = movie_mod.movie_dir(ws, key[1])
                st = movie_mod.read_status(mdir)
                if st.get("state") in ("running", "queued"):
                    st.update(state="failed" if p.returncode not in (-15, -9) else "interrupted", error=st.get("error") or f"the movie worker exited with code {p.returncode} (see worker.log)")
                    movie_mod.write_json(os.path.join(mdir, "status.json"), st)

    def _movie_job(self, ws, mid, action):
        mdir = movie_mod.movie_dir(ws, mid)
        if movie_mod.read_json(os.path.join(mdir, "request.json")) is None:
            raise TomoHubError("no_movie", f"no movie {mid!r}", "id", f"movies: {[m['id'] for m in movie_mod.list_movies(ws)]}")
        st = movie_mod.read_status(mdir)
        if action == "poll":
            log = os.path.join(mdir, "worker.log")
            return {"id": f"movie:{mid}", **{k: st.get(k) for k in ("state", "done", "seconds", "error", "format")}, "frames": movie_mod.read_json(os.path.join(mdir, "request.json"))["n_frames"],
                    "path": movie_mod.output_path(mdir), "log_tail": open(log).read()[-600:] if st.get("state") == "failed" and os.path.exists(log) else ""}
        if action == "cancel":
            open(os.path.join(mdir, "cancel"), "w").close()
            p = self.procs.get((ws, mid, "movie"))
            if p is not None and p.poll() is None:
                threading.Timer(5.0, lambda: p.poll() is None and p.terminate()).start()
            return {"id": f"movie:{mid}", "cancelling": True}
        raise TomoHubError("bad_action", f"unknown action {action!r}", "action", "use list, poll or cancel")

    def movie_file(self, name):
        """The file of a movie for the browser: name = m1.mp4 | m1.gif | m1.png (the poster)."""
        scan = self.need_scan()
        mid, _, ext = name.partition(".")
        if not re.fullmatch(r"m\d+", mid) or ext not in ("mp4", "gif", "png"):
            raise TomoHubError("bad_name", f"{name!r}", "name", "m1.mp4")
        path = os.path.join(movie_mod.movie_dir(scan.workspace.root, mid), "poster.png" if ext == "png" else f"movie.{ext}")
        if not os.path.exists(path):
            raise TomoHubError("no_movie", f"{name!r} does not exist (yet)", "name", "poll the job")
        return path

    # ------------------------------------------------------------------ Fourier volumes (M5)
    FOURIER_PARAMS = {"recon": None, "rows": None, "crop": None, "window": "hann", "quantity": "log_amplitude", "backend": "auto", "dry_run": False, "force": False}

    def _run_fourier(self, params: dict) -> dict:
        """run_job kind fourier: the centred 3D Fourier transform of a finished Reconstruction as a new Volume `f<k>` (fourier.py), viewable in the Slice viewer with the
        Cursor in frequency coordinates. params: recon (null = newest), rows [r0, r1] and crop [y0, y1, x0, x1] (voxels of the Reconstruction; default all), window
        hann|tukey|none, quantity log_amplitude|amplitude, backend auto|numpy|torch, dry_run, force (run although the estimate is above the CPU limit)."""
        bad = set(params) - set(self.FOURIER_PARAMS)
        if bad:
            raise TomoHubError("unknown_parameter", f"unknown fourier parameters {sorted(bad)}", "params", f"use {sorted(self.FOURIER_PARAMS)}")
        prm = {**self.FOURIER_PARAMS, **params}
        if prm["window"] not in fourier.WINDOWS:
            raise TomoHubError("bad_value", f"window {prm['window']!r}", "window", f"use {fourier.WINDOWS}")
        if prm["quantity"] not in fourier.QUANTITIES:
            raise TomoHubError("bad_value", f"quantity {prm['quantity']!r}", "quantity", f"use {fourier.QUANTITIES}")
        with self.lock:
            scan = self.need_scan()
            ws = scan.workspace.root
            done = recons.finished(ws)
            rid = prm["recon"] or (done[-1]["id"] if done else None)
            if rid is None or rid not in [r["id"] for r in done]:
                raise TomoHubError("no_recon", f"no finished Reconstruction {rid!r}", "recon", f"finished ids: {[r['id'] for r in done]}")
            meta = recons.read_json(os.path.join(recons.recon_dir(ws, rid), "meta.json"), {})
            nz, ny, nx = meta["shape"]
            r0, r1 = prm["rows"] or (0, nz)
            y0, y1, x0, x1 = prm["crop"] or (0, ny, 0, nx)
            if not (0 <= r0 < r1 <= nz and 0 <= y0 < y1 <= ny and 0 <= x0 < x1 <= nx):
                raise TomoHubError("bad_region", f"rows {[r0, r1]} / crop {[y0, y1, x0, x1]} outside the volume {[nz, ny, nx]}", "rows", "rows are in 0..shape[0], crop is [y0, y1, x0, x1] within shape[1], shape[2]")
            shape = (r1 - r0, y1 - y0, x1 - x0)
            gpu = prm["backend"] in ("auto", "torch") and fourier.torch_cuda_ok(shape)
            if prm["backend"] == "torch" and not gpu:
                raise TomoHubError("no_gpu", "the torch backend needs a CUDA GPU with room for the volume", "backend", "use backend auto or numpy")
            est = fourier.estimate(shape, "torch" if gpu else "numpy")
            if not gpu and est["peak_gb"] > fourier.CPU_MAX_GB and not prm["force"]:
                raise TomoHubError("too_heavy_for_cpu", f"the transform needs about {est['peak_gb']} GB of memory ({est})", "rows",
                                   "reduce rows or crop, run the viewer on the GPU pod, or pass force: true")
            shown = {"source": rid, "rows": [r0, r1], "crop": [y0, y1, x0, x1], "window": prm["window"], "quantity": prm["quantity"], "shape": list(shape)}
            if prm["dry_run"]:
                return {"dry_run": True, "fourier": shown, "estimate": est}
            fid = recons.new_id(ws, "f")
            fdir = recons.recon_dir(ws, fid)
            recons.write_json(os.path.join(fdir, "recipe.json"), {"kind": "fourier", "source": rid, "rows": [r0, r1], "crop": [y0, y1, x0, x1], "window": prm["window"],
                                                                     "quantity": prm["quantity"], "backend": prm["backend"]})
            recons.write_json(os.path.join(fdir, "status.json"), {"state": "queued", "created": time.time(), "done_rows": 0, "total_rows": shape[0]})
            log = open(os.path.join(fdir, "worker.log"), "a")
            self.procs[(ws, fid)] = subprocess.Popen([sys.executable, "-m", "tomohub.fourier", fdir], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            return {"id": fid, "state": "running", "fourier": shown, "estimate": est,
                    "next": f"jobs(action='poll', id='{fid}'); view it in a Slice viewer: apply {{panels: {{'new:f': {{type: 'viewer', params: {{recon: '{fid}'}}}}}}}}"}

    # ------------------------------------------------------------------ re-projection jobs (M4)
    REPROJECT_PARAMS = {"recon": None, "views": "all", "store_fit": True, "backend": "auto", "block_gb": 4.0, "dry_run": False, "force_cpu": False, "resume": False, "force": False}

    def _reproj_proc_alive(self, ws, rid):
        p = self.procs.get((ws, rid, "reproj"))
        if p is not None and p.poll() is None and reproject.read_status(recons.recon_dir(ws, rid)).get("state") not in ("running", "queued"):
            try:
                p.wait(timeout=5)                             # it has said it is finished and is exiting
            except subprocess.TimeoutExpired:
                pass
        return p is not None and p.poll() is None

    def _run_reproject(self, params: dict) -> dict:
        """run_job kind reproject: forward-project a finished Reconstruction at every Projection's angle and compare with the measured attenuation (reproject.py).
        params: recon (null = newest finished), views all|used, store_fit, backend, block_gb, dry_run, force_cpu, resume (continue an interrupted job), force (redo a finished one)."""
        bad = set(params) - set(self.REPROJECT_PARAMS)
        if bad:
            raise TomoHubError("unknown_parameter", f"unknown reproject parameters {sorted(bad)}", "params", f"use {sorted(self.REPROJECT_PARAMS)}")
        prm = {**self.REPROJECT_PARAMS, **params}
        with self.lock:
            scan = self.need_scan(projections=True)
            ws = scan.workspace.root
            done = recons.finished(ws)
            rid = prm["recon"] or (done[-1]["id"] if done else None)
            if rid is None or recons.read_json(os.path.join(recons.recon_dir(ws, str(rid)), "recipe.json")) is None:
                raise TomoHubError("no_recon", f"no Reconstruction {rid!r}", "recon", f"finished ids: {[r['id'] for r in done]}")
            if recons.read_status(ws, rid).get("state") != "done":
                raise TomoHubError("not_finished", f"{rid} is not finished", "recon", "wait for the reconstruction job to end")
            rdir = recons.recon_dir(ws, rid)
            recipe = recons.read_json(os.path.join(rdir, "recipe.json"))
            if recipe.get("kind", "reconstruct") != "reconstruct":
                raise TomoHubError("not_a_reconstruction", f"{rid} is a {recipe['kind']} volume, not a Reconstruction of the Scan", "recon", f"finished Reconstructions: {[r['id'] for r in done]}")
            rscan = recons.read_json(os.path.join(rdir, "scan.json"))
            info = reproject.start_info(recipe, scan.n, prm)
            backend = prm["backend"] if prm["backend"] != "auto" else ("astra_torch" if recon.astra_available() else "numpy")
            info["backend"] = backend
            if backend == "numpy" and info["cpu_seconds"] > recipe_mod.CPU_REFUSE_SECONDS and not prm["force_cpu"]:
                raise TomoHubError("too_heavy_for_cpu", f"the numpy reference would take about {info['cpu_seconds'] // 60} minutes ({info})", "backend",
                                   "run the viewer on the GPU pod, use views='used', or pass force_cpu: true")
            if prm["dry_run"]:
                return {"dry_run": True, "recon": rid, "plan": info, "caveat": reproject.CAVEAT}
            d = reproject.reproj_dir(rdir)
            st = reproject.read_status(rdir)
            if self._reproj_proc_alive(ws, rid):
                raise TomoHubError("already_running", f"the re-projection of {rid} is running", "recon", "cancel it first: jobs(cancel, id='reproj:%s')" % rid)
            if st.get("state") not in (None, "none") and not prm["resume"] and not prm["force"]:
                raise TomoHubError("exists", f"{rid} already has a re-projection ({st.get('state')})", "recon", "pass resume: true to continue an interrupted one or force: true to redo it")
            if prm["resume"] and st.get("state") in (None, "none"):
                raise TomoHubError("nothing_to_resume", f"{rid} has no re-projection to resume", "resume", "start one without resume")
            if prm["resume"] and st.get("state") == "done":
                raise TomoHubError("already_done", f"the re-projection of {rid} is finished", "resume", "force: true redoes it")
            if prm["resume"]:
                try:
                    os.remove(os.path.join(d, "cancel"))
                except OSError:
                    pass
                st.update(state="queued", error=None)
                recons.write_json(os.path.join(d, "status.json"), st)
            else:
                import shutil
                shutil.rmtree(d, ignore_errors=True)
                os.makedirs(d)
                views = list(range(scan.n)) if prm["views"] == "all" else list(recipe["views"])
                recons.write_json(os.path.join(d, "job.json"), {"views": views, "store_fit": bool(prm["store_fit"]), "backend": backend, "block_gb": float(prm["block_gb"])})
                recons.write_json(os.path.join(d, "status.json"), {"state": "queued", "created": time.time(), "done_rows": 0, "done_blocks": []})
            log = open(os.path.join(d, "worker.log"), "a")
            self.procs[(ws, rid, "reproj")] = subprocess.Popen([sys.executable, "-m", "tomohub.reproject", rdir], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            return {"id": f"reproj:{rid}", "state": "running", "plan": info, "caveat": reproject.CAVEAT,
                    "next": f"jobs(action='poll', id='reproj:{rid}'); view with a panel: apply {{panels: {{'new:e': {{type: 'reproj', params: {{recon: '{rid}'}}}}}}}}"}

    def _reap_reproj(self, ws: str):
        for r in recons.list_recons(ws):
            rdir = recons.recon_dir(ws, r["id"])
            st = reproject.read_status(rdir)
            if st.get("state") not in ("running", "queued"):
                continue
            p = self.procs.get((ws, r["id"], "reproj"))
            if p is not None and p.poll() is None:
                continue
            if p is None:
                try:
                    os.kill(int(st.get("pid") or 0), 0)
                    continue
                except (OSError, ValueError):
                    pass
            st.update(state="failed" if p is not None and p.returncode not in (-15, -9) else "interrupted",
                      error=st.get("error") or "the worker is gone (killed, preempted or the viewer restarted); resume with run_job(reproject, {recon, resume: true})")
            recons.write_json(os.path.join(reproject.reproj_dir(rdir), "status.json"), st)

    def reproj_summary(self, ws, rid) -> dict | None:
        rdir = recons.recon_dir(ws, rid)
        st = reproject.read_status(rdir)
        if st.get("state") == "none":
            return None
        out = {"state": st.get("state"), "done_rows": st.get("done_rows"), "total_rows": st.get("total_rows"), "seconds": st.get("seconds"), "error": st.get("error")}
        summ = st.get("summary") or {}
        if st.get("state") == "done" and "rms_centred" not in summ:                 # written before the centred figures existed
            full = reproject.read_stats(rdir)
            if full:
                o = full["overall"]
                summ = {**summ, "rms_centred": o["rms_centred"], "offset": o["mean"]}
        out.update(summ)
        return out

    def _reap(self, ws: str):
        """Notice workers that ended without saying so (killed, out of memory, the viewer restarted)."""
        for key, p in list(self.procs.items()):
            if len(key) != 2:                     # pyramid builders have their own state file
                continue
            w, rid = key
            if w == ws and p.poll() is not None and recons.read_status(ws, rid).get("state") in ("running", "queued"):
                st = recons.read_status(ws, rid)
                st.update(state="failed" if p.returncode not in (-15, -9) else "interrupted", error=st.get("error") or f"worker exited with code {p.returncode} (see worker.log)")
                recons.write_json(os.path.join(recons.recon_dir(ws, rid), "status.json"), st)
        for r in recons.list_recons(ws):
            if r["state"] in ("running", "queued") and (ws, r["id"]) not in self.procs:       # left behind by an earlier viewer process
                st = recons.read_status(ws, r["id"])
                try:
                    os.kill(int(st.get("pid") or 0), 0)
                except (OSError, ValueError):
                    st.update(state="interrupted", error="the worker is gone (preempted or the machine restarted); resume it with run_job(reconstruct, {resume: id})")
                    recons.write_json(os.path.join(recons.recon_dir(ws, r["id"]), "status.json"), st)

    def jobs_info(self, action: str = "list", id: str | None = None) -> dict:
        """list | poll(id) | cancel(id): Reconstruction jobs of the open Scan's Workspace."""
        scan = self.need_scan()
        ws = scan.workspace.root
        with self.lock:
            self._reap(ws)
            self._reap_reproj(ws)
            self._reap_movies(ws)
            if action == "list":
                return {"reconstructions": [{**r, "reprojection": self.reproj_summary(ws, r["id"])} for r in recons.list_recons(ws)], "movies": movie_mod.list_movies(ws)}
            if id is not None and str(id).startswith("reproj:"):
                return self._reproj_job(ws, str(id)[7:], action)
            if id is not None and str(id).startswith("movie:"):
                return self._movie_job(ws, str(id)[6:], action)
            if id is None or recons.read_json(os.path.join(recons.recon_dir(ws, id), "recipe.json")) is None:
                raise TomoHubError("no_recon", f"no Reconstruction {id!r}", "id", f"ids: {[r['id'] for r in recons.list_recons(ws)]}")
            if action == "poll":
                st = recons.read_status(ws, id)
                log = os.path.join(recons.recon_dir(ws, id), "worker.log")
                tail = open(log).read()[-600:] if os.path.exists(log) else ""
                return {"id": id, **{k: st.get(k) for k in ("state", "done_rows", "total_rows", "backend", "seconds", "error")}, "meta": recons.read_json(os.path.join(recons.recon_dir(ws, id), "meta.json")),
                        "log_tail": tail if st.get("state") == "failed" else ""}
            if action == "cancel":
                open(os.path.join(recons.recon_dir(ws, id), "cancel"), "w").close()
                p = self.procs.get((ws, id))
                if p is not None and p.poll() is None:
                    threading.Timer(5.0, lambda: p.poll() is None and p.terminate()).start()       # a block may take long: the file is checked between blocks
                return {"id": id, "cancelling": True}
        raise TomoHubError("bad_action", f"unknown action {action!r}", "action", "use list, poll or cancel")

    def _reproj_job(self, ws, rid, action):
        rdir = recons.recon_dir(ws, rid)
        st = reproject.read_status(rdir)
        if st.get("state") == "none":
            raise TomoHubError("no_reprojection", f"{rid} has no re-projection", "id", "start one with run_job(reproject, {recon: ...})")
        if action == "poll":
            log = os.path.join(reproject.reproj_dir(rdir), "worker.log")
            return {"id": f"reproj:{rid}", **{k: st.get(k) for k in ("state", "done_rows", "total_rows", "backend", "seconds", "error")}, "summary": self.reproj_summary(ws, rid),
                    "log_tail": open(log).read()[-600:] if st.get("state") == "failed" and os.path.exists(log) else ""}
        if action == "cancel":
            open(os.path.join(reproject.reproj_dir(rdir), "cancel"), "w").close()
            p = self.procs.get((ws, rid, "reproj"))
            if p is not None and p.poll() is None:
                threading.Timer(5.0, lambda: p.poll() is None and p.terminate()).start()
            return {"id": f"reproj:{rid}", "cancelling": True}
        raise TomoHubError("bad_action", f"unknown action {action!r}", "action", "use list, poll or cancel")

    @staticmethod
    def _job_label(j: dict) -> str:
        return {"centre_sweep": "rotation-centre sweep", "frame_stats": "frame statistics of all projections"}.get(j["kind"], j["kind"]) + (f" · {j['phase']}" if j.get("phase") else "")

    def _recon_job_entries(self) -> list:
        sc = self.scan
        if sc is None:
            return []
        ws = sc.workspace.root
        self._reap(ws)
        self._reap_reproj(ws)
        self._reap_movies(ws)
        out = []
        for r in recons.list_recons(ws):
            if r["state"] in ("running", "queued"):
                if r["kind"] == "fourier":
                    what = f"Fourier transform of {r['source']}" + (f" · rows {r['rows'][0]}–{r['rows'][1]}" if r.get("rows") else "")
                else:
                    what = "reconstruct" + (f" · rows {r['rows'][0]}–{r['rows'][1]}" if r.get("rows") else "") + (f" · bin {r['bin']}" if (r.get("bin") or 1) > 1 else "") \
                        + (f" · centre {r['centre']:.2f}" if isinstance(r.get("centre"), (int, float)) else "") + (f" · {r['filter']}" if r.get("filter") else "") + (f" · {r['n_views']} views" if r.get("n_views") else "")
                out.append({"kind": r["kind"], "id": r["id"], "key": r["id"], "state": "running", "done": r["done_rows"] or 0, "total": r["total_rows"] or 0, "label": f"{r['id']} · {what}", "unit": "rows", "cancel": True})
            st = reproject.read_status(recons.recon_dir(ws, r["id"]))
            if st.get("state") in ("running", "queued"):
                out.append({"kind": "reproject", "id": f"reproj:{r['id']}", "key": f"reproj:{r['id']}", "state": "running", "done": st.get("done_rows") or 0, "total": st.get("total_rows") or 0,
                            "label": f"{r['id']} · re-projection error", "unit": "rows", "cancel": True})
            out += self._prepare_entries(ws, r)
        for m in movie_mod.list_movies(ws):
            if m["state"] in ("running", "queued"):
                out.append({"kind": "movie", "id": f"movie:{m['id']}", "key": f"movie:{m['id']}", "state": "running", "done": m["done"] or 0, "total": m["frames"],
                            "label": f"{m['id']} · movie, {m['sweep']} sweep of {', '.join(m['panels'])}", "unit": "frames", "cancel": True})
        return out

    PREPARE_STALE = 90.0        # seconds: a progress record older than this belongs to a builder that is gone

    def _prepare_entries(self, ws, r) -> list:
        """What is being prepared so that a finished Volume can be browsed: the zoom levels (pyramid.json, written by whichever process builds them) and this node's x-ordered copy
        of a big Volume (`<copy>.progress`). They have no cancel: the builders are cheap to leave running and are restarted when needed."""
        out, rdir = [], recons.recon_dir(ws, r["id"])
        pj = os.path.join(pyramid.pyramid_dir(rdir), "pyramid.json")
        pm = recons.read_json(pj, {}) if r["state"] == "done" else {}
        if pm.get("state") == "building" and pm.get("progress") and time.time() - os.path.getmtime(pj) < self.PREPARE_STALE:
            pr = pm["progress"]
            out.append({"kind": "pyramid", "id": f"pyramid:{r['id']}", "key": f"pyramid:{r['id']}", "state": "running", "done": int(1000 * pr["done"] / max(pr["total"], 1)), "total": 1000,
                        "label": f"{r['id']} · preparing the zoom levels ({pr['level']} of {pr['levels']})", "unit": "%", "cancel": False})
        pg = pyramid.x_cache_path(rdir) + ".progress"
        if os.path.exists(pg) and time.time() - os.path.getmtime(pg) < self.PREPARE_STALE:
            xp = recons.read_json(pg, {})
            if xp.get("total"):
                out.append({"kind": "x copy", "id": f"xcopy:{r['id']}", "key": f"xcopy:{r['id']}", "state": "running", "done": int(xp.get("done") or 0), "total": int(xp["total"]),
                            "label": f"{r['id']} · copying the volume to this node's disk (fast x-side views)", "unit": "rows", "cancel": False})
        return out

    def cancel_job(self, key: str) -> dict:
        """Cancel the running job whose Status entry has this `key` (what the page's cancel button sends)."""
        key = str(key)
        if key.startswith("centre_sweep:"):
            with self.lock:
                job = self.jobs.get(key)
                if job is None or job["state"] != "running":
                    raise TomoHubError("no_job", f"no running job {key!r}", "key", "see the Status for the running jobs")
                job["state"] = "cancelled"
            return {"cancelling": key}
        return self.jobs_info("cancel", key)

    def _volume_for(self, scan, rid):
        ws = scan.workspace.root
        if rid is None:
            done = recons.finished(ws)
            if not done:
                return None, None, None
            rid = done[-1]["id"]
        vol = recons.open_volume(ws, rid)
        return rid, vol, recons.read_json(os.path.join(recons.recon_dir(ws, rid), "meta.json"), {})

    def _render_slice(self, scan, prm, size):
        rid, vol, meta = self._volume_for(scan, prm["recon"])
        if vol is None:
            return render.message(size, "no finished Reconstruction yet\n(run_job reconstruct, then watch jobs)" if prm["recon"] is None else f"{prm['recon']} has no volume yet")
        ax = {"z": 0, "y": 1, "x": 2}[prm["axis"]]
        n = vol.shape[ax]
        idx = n // 2 if prm["index"] is None else int(prm["index"])
        if not 0 <= idx < n:
            return render.message(size, f"{prm['axis']} index {idx} outside 0..{n - 1}")
        img = np.asarray(vol[idx] if ax == 0 else vol[:, idx, :] if ax == 1 else vol[:, :, idx], np.float32)
        rng = prm["range"]
        lo, hi = (float(rng[0]), float(rng[1])) if isinstance(rng, list) else (tuple(np.percentile(img, rng["percentile"])) if isinstance(rng, dict) else tuple(meta.get("range") or np.percentile(img, (1, 99.5))))
        r = render.draw_slice(img, size[0], f"{rid} {prm['axis']}={idx}/{n - 1}  shape {tuple(vol.shape)}", lo, hi, prm["colormap"])
        r.range, r.info = (float(lo), float(hi)), {"n": int(n), "index": int(idx), "axis": prm["axis"]}
        return r

    # ------------------------------------------------------------------ Slice viewer: pyramid and tiles
    def _pyramid_meta(self, ws, rid):
        return recons.read_json(os.path.join(pyramid.pyramid_dir(recons.recon_dir(ws, rid)), "pyramid.json"), {})

    def ensure_pyramid(self, ws, rid) -> dict:
        """The pyramid description; starts a builder process if the levels are missing and nobody is building them."""
        meta = self._pyramid_meta(ws, rid)
        if meta.get("state") == "done":
            self.ensure_x_cache(ws, rid)
            return meta
        with self.lock:
            p = self.procs.get((ws, rid, "pyramid"))
            pj = os.path.join(pyramid.pyramid_dir(recons.recon_dir(ws, rid)), "pyramid.json")
            fresh = os.path.exists(pj) and time.time() - os.path.getmtime(pj) < 30 and meta.get("state") == "building"      # a builder elsewhere (the reconstruction worker) is working on it
            recon_running = recons.read_status(ws, rid).get("state") in ("running", "queued")
            if (p is None or p.poll() is not None) and not fresh and not recon_running and meta.get("state") != "failed":
                self.procs[(ws, rid, "pyramid")] = subprocess.Popen([sys.executable, "-m", "tomohub.worker", "pyramid", recons.recon_dir(ws, rid)],
                                                                    stdout=open(os.path.join(recons.recon_dir(ws, rid), "worker.log"), "a"), stderr=subprocess.STDOUT, start_new_session=True)
                meta = {**meta, "state": "building"}
        return meta

    def ensure_x_cache(self, ws, rid):
        """The node's x-ordered copy of a big Volume (pyramid.build_x_cache), or None while there is none: then a builder is started in the background. It is missing on a new
        pod, after /tmp was cleared, or when the Volume was rewritten. One builder at a time (each reads a whole Volume); a version of a Volume is tried once per viewer process."""
        rdir = recons.recon_dir(ws, rid)
        ready = pyramid.x_cache_ready(rdir)
        if ready:
            return ready
        try:
            if np.prod(recons.open_volume(ws, rid).shape) < pyramid.X_CACHE_MIN_VOXELS or recons.read_status(ws, rid).get("state") in ("running", "queued"):
                return None
            version = pyramid.x_cache_source(rdir)
        except (OSError, ValueError, AttributeError):
            return None
        with self.lock:
            busy = any(len(k) == 3 and k[2] == "xcache" and p.poll() is None for k, p in self.procs.items())
            if not busy and self._xc_tried.get((ws, rid)) != version:
                self._xc_tried[(ws, rid)] = version
                with open(os.path.join(rdir, "worker.log"), "a") as log:
                    self.procs[(ws, rid, "xcache")] = subprocess.Popen([sys.executable, "-m", "tomohub.worker", "xcache", rdir, str(pyramid.X_CACHE_MIN_VOXELS)],
                                                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        return None

    def volume_meta(self, rid=None, against=None, display="a") -> dict:
        scan = self.need_scan()
        ws = scan.workspace.root
        rid, vol, meta = self._volume_for(scan, rid)
        if vol is None:
            return {"recon": None, "note": "no finished Reconstruction yet"}
        pm = self.ensure_pyramid(ws, rid)
        out = {"recon": rid, "shape": list(vol.shape), "range": meta.get("range"), "tile": pyramid.TILE,
               "pyramid": {k: pm.get(k) for k in ("state", "levels", "done_levels", "qlo", "qhi", "error", "progress")}, "fourier": meta.get("fourier")}
        if display in COMPARE_DISPLAYS and display != "diff":
            if not against:
                raise TomoHubError("no_against", f"display {display} needs `against`, the Reconstruction to compare with", "against", "set params.against to another id, e.g. r2")
            _, vb, mb = self._volume_for(scan, against)
            if vb is None:
                raise TomoHubError("no_recon", f"{against!r} has no finished volume", "against", f"ids: {[r['id'] for r in recons.list_recons(ws)]}")
            if tuple(vb.shape) != tuple(vol.shape):
                raise TomoHubError("grid_mismatch", f"{rid} is {tuple(vol.shape)} and {against} is {tuple(vb.shape)}: they do not share a Grid", "against",
                                   "compare Reconstructions with the same rows, binning and detector width (re-run one with matching rows/bin)")
            pb = self.ensure_pyramid(ws, against)
            out["against"] = against
            out["against_pyramid"] = {k: pb.get(k) for k in ("state", "qlo", "qhi")}
            out["against_range"] = mb.get("range")
            if pm.get("state") != "done" or pb.get("state") != "done":
                out["pyramid"] = {"state": "building", "levels": pm.get("levels"), "done_levels": [0], "qlo": None, "qhi": None}
            else:
                out["pyramid"] = {**out["pyramid"], "done_levels": sorted(set(pm["done_levels"]) & set(pb["done_levels"]))}
        if display == "diff":
            if not against:
                raise TomoHubError("no_against", "display diff needs `against`, the Reconstruction to subtract", "against", "set params.against to another id, e.g. r2")
            _, vb, _ = self._volume_for(scan, against)
            if vb is None:
                raise TomoHubError("no_recon", f"{against!r} has no finished volume", "against", f"ids: {[r['id'] for r in recons.list_recons(ws)]}")
            if tuple(vb.shape) != tuple(vol.shape):
                raise TomoHubError("grid_mismatch", f"{rid} is {tuple(vol.shape)} and {against} is {tuple(vb.shape)}: they do not share a Grid", "against",
                                   "compare Reconstructions with the same rows, binning and detector width (re-run one with matching rows/bin)")
            pb = self.ensure_pyramid(ws, against)
            out["against"] = against
            if pm.get("state") != "done" or pb.get("state") != "done":
                out["pyramid"] = {"state": "building", "levels": pm.get("levels"), "done_levels": [0], "qlo": None, "qhi": None}
            else:
                d = self._diff_stats(ws, rid, against, pm, pb)
                out["range"] = d["range"]
                out["pyramid"] = {"state": "done", "levels": pm.get("levels"), "done_levels": sorted(set(pm["done_levels"]) & set(pb["done_levels"])), "qlo": d["qlo"], "qhi": d["qhi"], "error": None}
        return out

    def _diff_stats(self, ws, a, b, pa, pb) -> dict:
        """Quantisation and display range of A - B, from a sample of a coarse level (cached): symmetric about 0."""
        key = ("diffstats", ws, a, b, pa.get("finished"), pb.get("finished"))
        with self.lock:
            if key in self._cache:
                return self._cache[key]
        k = min(2, max(pa["done_levels"]), max(pb["done_levels"]))
        la, lb = pyramid.open_levels(recons.recon_dir(ws, a), pa)[k], pyramid.open_levels(recons.recon_dir(ws, b), pb)[k]
        d = (np.asarray(la[::2, ::2, ::2], np.float32) - np.asarray(lb[::2, ::2, ::2], np.float32)).ravel()
        q = float(np.percentile(np.abs(d), 99.99)) * 1.25 or 1e-12
        r = float(np.percentile(np.abs(d), 99.5)) or q / 2
        res = {"qlo": -q, "qhi": q, "range": [-r, r]}
        with self.lock:
            self._cache[key] = res
        return res

    def _level_arrays(self, ws, rid):
        pj = os.path.join(pyramid.pyramid_dir(recons.recon_dir(ws, rid)), "pyramid.json")
        mt = os.path.getmtime(pj) if os.path.exists(pj) else 0
        with self.lock:
            cached = self._levels.get((ws, rid))
            if cached is None or cached[0] != mt:
                meta = self._pyramid_meta(ws, rid)
                self._levels[(ws, rid)] = cached = (mt, meta, pyramid.open_levels(recons.recon_dir(ws, rid), meta))
        return cached

    def tile_diff(self, rid, against, axis, index, level, tx, ty) -> np.ndarray:
        """A tile of (rid - against), quantised over the pair's symmetric range."""
        scan = self.need_scan()
        ws = scan.workspace.root
        _, ma, la = self._level_arrays(ws, rid)
        _, mb, lb = self._level_arrays(ws, against)
        if ma.get("state") != "done" or mb.get("state") != "done" or level not in la or level not in lb:
            raise TomoHubError("level_not_ready", f"level {level} of {rid} and {against} is not built yet", "level", "the viewer shows coarser levels meanwhile")
        d = self._diff_stats(ws, rid, against, ma, mb)
        try:
            a = pyramid.tile_float(la[level], axis, int(index) >> level, tx, ty) - pyramid.tile_float(lb[level], axis, int(index) >> level, tx, ty)
        except IndexError:
            raise TomoHubError("tile_outside", "tile outside the plane", "tx/ty", "")
        return pyramid.quantise(a, d["qlo"], d["qhi"])

    def tile(self, rid, axis, index, level, tx, ty) -> np.ndarray:
        """One 16-bit tile of a plane at a pyramid level (index in level-0 voxels). Raises `level_not_ready` while the pyramid is still being built."""
        scan = self.need_scan()
        ws = scan.workspace.root
        pj = os.path.join(pyramid.pyramid_dir(recons.recon_dir(ws, rid)), "pyramid.json")
        mt = os.path.getmtime(pj) if os.path.exists(pj) else 0
        with self.lock:
            cached = self._levels.get((ws, rid))
            if cached is None or cached[0] != mt:
                meta = self._pyramid_meta(ws, rid)
                self._levels[(ws, rid)] = cached = (mt, meta, pyramid.open_levels(recons.recon_dir(ws, rid), meta))
        _, meta, levels = cached
        if axis not in pyramid.PLANES:
            raise TomoHubError("bad_axis", f"axis {axis!r}", "axis", "use z, y or x")
        if "qlo" not in meta or level not in levels:
            raise TomoHubError("level_not_ready", f"level {level} of {rid} is not built yet", "level", "the viewer shows coarser levels meanwhile")
        try:
            xc = self.ensure_x_cache(ws, rid) if axis == "x" and level == 0 else None
            if xc:                                                                        # the local transposed copy: contiguous reads
                key = ("xc", xc, os.stat(xc).st_mtime_ns)                                 # a rebuilt copy is mapped afresh
                with self.lock:
                    arr = self._levels.get(key)
                    if arr is None:
                        arr = self._levels[key] = np.load(xc, mmap_mode="r")
                return pyramid.tile_u16_xcache(arr, int(index), tx, ty, meta["qlo"], meta["qhi"])
            return pyramid.tile_u16(levels[level], axis, int(index) >> level, tx, ty, meta["qlo"], meta["qhi"])
        except IndexError:
            raise TomoHubError("tile_outside", "tile outside the plane", "tx/ty", "")

    def _viewer_planes(self, vol, cursor):
        z, y, x = cursor if cursor else [s // 2 for s in vol.shape]
        z, y, x = min(max(z, 0), vol.shape[0] - 1), min(max(y, 0), vol.shape[1] - 1), min(max(x, 0), vol.shape[2] - 1)
        return (z, y, x), {"z": np.asarray(vol[z], np.float32), "y": np.asarray(vol[:, y, :], np.float32), "x": np.asarray(vol[:, :, x], np.float32)}

    def _render_viewer(self, scan, prm, size):
        rid, vol, meta = self._volume_for(scan, prm["recon"])
        if vol is None:
            return render.message(size, "no finished Reconstruction yet\n(run_job reconstruct, then watch jobs)")
        cur, planes = self._viewer_planes(vol, prm["cursor"])
        label, drange = rid, meta.get("range")
        if prm["display"] == "diff":
            vm = self.volume_meta(prm["recon"], prm["against"], "diff")          # raises grid_mismatch / no_against with hints
            _, vb, _ = self._volume_for(scan, prm["against"])
            _, planes_b = self._viewer_planes(vb, prm["cursor"])
            planes = {a: planes[a] - planes_b[a] for a in planes}
            label, drange = f"{rid} - {prm['against']}", vm.get("range")
        elif prm["display"] in COMPARE_DISPLAYS:
            self.volume_meta(prm["recon"], prm["against"], prm["display"])
            _, vb, _ = self._volume_for(scan, prm["against"])
            _, planes_b = self._viewer_planes(vb, prm["cursor"])
            mode = "checker" if prm["display"] == "checker" else "curtain"       # a still picture cannot blink: it shows the curtain
            planes = {a: render.compose_pair(planes[a], planes_b[a], mode, prm["split"], prm["cell"]) for a in planes}
            label = f"{rid} | {prm['against']} ({mode})"
        rng = prm["range"]
        lo, hi = (float(rng[0]), float(rng[1])) if isinstance(rng, list) else tuple(drange or np.percentile(planes["z"], (1, 99.5)))
        marks = {"z": (cur[1], cur[2]), "y": (cur[0], cur[2]), "x": (cur[0], cur[1])} if prm.get("crosshair", True) else {}      # (row, column) of the Cursor in each plane's image
        parts = [render.draw_slice(planes[a], size[0], f"{label} {a} = {cur[{'z': 0, 'y': 1, 'x': 2}[a]]}   cursor (z,y,x) = {tuple(cur)}", lo, hi, prm["colormap"], marks.get(a)) for a in ("z", "y", "x")]
        r = render.stack(parts)
        r.range, r.info = (float(lo), float(hi)), {"cursor": list(cur), "shape": list(vol.shape)}
        return r

    def _compare_recons(self, scan, given: dict) -> dict:
        """Numbers for two Reconstructions of the same Grid: RMS and mean difference, correlation, PSNR against the first one's range, and the RMS difference per z slice.
        Computed on the first pyramid level (a quarter of the voxels... an eighth) when it exists; the centre z slice also at full resolution."""
        a, b = given.get("a"), given.get("b")
        if not a or not b:
            raise TomoHubError("invalid_value", "compare_recons needs params {a: id, b: id}", "params", 'e.g. {"a": "r1", "b": "r2"}')
        ws = scan.workspace.root
        ra, va, ma = self._volume_for(scan, a)
        rb, vb, mb = self._volume_for(scan, b)
        if va is None or vb is None:
            raise TomoHubError("no_recon", "both Reconstructions must be finished", "params", f"ids: {[r['id'] for r in recons.list_recons(ws)]}")
        if tuple(va.shape) != tuple(vb.shape):
            raise TomoHubError("grid_mismatch", f"{a} is {tuple(va.shape)} and {b} is {tuple(vb.shape)}: they do not share a Grid", "params", "compare Reconstructions with the same rows, binning and detector width")
        key = ("compare", ws, a, b, os.path.getmtime(os.path.join(recons.recon_dir(ws, a), "volume.npy")), os.path.getmtime(os.path.join(recons.recon_dir(ws, b), "volume.npy")))
        with self.lock:
            if key in self._cache:
                return self._cache[key]
        pa, pb = self._pyramid_meta(ws, a), self._pyramid_meta(ws, b)
        k = 1 if 1 in pa.get("done_levels", []) and 1 in pb.get("done_levels", []) else 0
        A = np.asarray(pyramid.open_levels(recons.recon_dir(ws, a), pa)[k] if k else va[::2, ::2, ::2], np.float32)
        B = np.asarray(pyramid.open_levels(recons.recon_dir(ws, b), pb)[k] if k else vb[::2, ::2, ::2], np.float32)
        d = A - B
        rmse = float(np.sqrt(np.mean(d ** 2)))
        lo, hi = np.percentile(A[::2, ::2, ::2], (1, 99.5))
        per_z = np.sqrt((d ** 2).mean(axis=(1, 2)))
        if len(per_z) > 64:
            per_z = np.array([c.mean() for c in np.array_split(per_z, 64)])
        mid = va.shape[0] // 2
        full = np.asarray(va[mid], np.float32) - np.asarray(vb[mid], np.float32)
        res = {"a": a, "b": b, "shape": list(va.shape), "computed_on": f"pyramid level {k} {list(A.shape)}", "rmse": rmse, "mean_difference": float(d.mean()), "max_abs_difference": float(np.abs(d).max()),
               "rmse_over_std_of_a": rmse / max(float(A.std()), 1e-12), "correlation": float(np.corrcoef(A[::2, ::2, ::2].ravel(), B[::2, ::2, ::2].ravel())[0, 1]),
               "psnr_db_against_a_range": float(20 * np.log10(max(hi - lo, 1e-12) / max(rmse, 1e-12))), "rmse_per_z": [float(x) for x in per_z],
               "rmse_centre_slice_full_resolution": float(np.sqrt(np.mean(full ** 2))), "centre_slice": mid,
               "note": "differences of two Reconstructions, not an error against a truth: neither is assumed right"}
        with self.lock:
            self._cache[key] = res
        return res

    # ------------------------------------------------------------------ rotation centre
    def _centre_params(self, given: dict) -> dict:
        return clean_params(PANEL_SPECS["centre"], given or {}, "params")

    def _mirror(self, scan, prm):
        key = ("mirror", self.token(scan), prm["rows"])
        return self._bounded(key, lambda: centre.mirror(scan, n_rows=prm["rows"]))

    def _sweep_spec(self, scan, prm) -> dict:
        """Everything that decides a sweep's result, with the automatic choices resolved (this is also the cache key)."""
        h, w = scan.shape
        if scan.angles is None:
            raise TomoHubError("no_angles", "a sweep needs the scan's angles", "angles", "give them with scan_edit")
        if (scan.spec.get("geometry") or {}).get("kind", "parallel") != "parallel":
            raise TomoHubError("not_supported", "centre sweeps are for parallel-beam CT; laminography centres are not implemented yet", "geometry", "use a CT scan")
        row = int(prm["row"]) if prm["row"] is not None else h // 2
        if not 0 <= row < h:
            raise TomoHubError("index_out_of_range", f"row {row} outside 0..{h - 1}", "row", f"use 0..{h - 1}")
        step = float(prm["step"] or 1.0)
        note = "given"
        if prm["from_col"] is not None and prm["to_col"] is not None:
            lo, hi = float(prm["from_col"]), float(prm["to_col"])
        else:
            committed = (scan.spec.get("rotation_centre") or {}).get("column")
            if committed is not None:
                c0, note = float(committed), "around the committed centre"
            else:
                try:
                    c0, note = self._mirror(scan, prm)["centre"], "around the mirror estimate"
                except TomoHubError:
                    c0, note = (w - 1) / 2.0, "around the image centre"
            lo, hi = c0 - 8.0, c0 + 8.0
        if not (lo < hi and 0 <= lo and hi <= w - 1):
            raise TomoHubError("invalid_value", f"candidate range {lo:.2f}..{hi:.2f} must satisfy 0 <= from < to <= {w - 1}", "from_col/to_col", "give columns inside the detector")
        n = int(round((hi - lo) / step)) + 1
        if n > 201:
            raise TomoHubError("too_many_candidates", f"{n} candidates; at most 201", "step", "use a larger step or a narrower range (sweep coarsely, then refine)")
        sel = scan.selected()
        stride = max(1, int(np.ceil(len(sel) / prm["max_views"])))
        return {"row": row, "centres": [round(lo + k * step, 6) for k in range(n)], "filter": prm["filter"], "pad_factor": prm["pad_factor"], "metric": prm["metric"],
                "bin": int(prm["bin"] or centre.auto_bin(w, recon.astra_available())), "view_stride": stride, "n_selected": int(len(sel)), "selection": hashlib.sha1(sel.tobytes()).hexdigest()[:12], "destripe": prm["destripe"], "n_mosaic": prm["n_mosaic"], "refine": prm["refine"],
                "candidates": note}

    def _centre_row_sinogram(self, scan, spec):
        sel = scan.selected()[::spec["view_stride"]]
        key = ("centre-counts", self.token(scan), spec["row"], hashlib.sha1(sel.tobytes()).hexdigest()[:12])
        counts = self._bounded(key, lambda: scan.read_many(sel, "counts", row_slice=spec["row"]))
        att = display.apply("attenuation", counts, scan.dark[spec["row"]], scan.flat("mean")[spec["row"]])
        if spec["destripe"]:
            att = recon.destripe(att[:, None, :], 31)[:, 0, :]
        return att, scan.angles[sel]

    def _centre_sweep_or_job(self, scan, prm):
        """The sweep's result if cached, else start it in the background: (result, None) or (None, job)."""
        spec = self._sweep_spec(scan, prm)
        key = hashlib.sha1(json.dumps([spec, self.token(scan)], sort_keys=True).encode()).hexdigest()[:16]
        path = os.path.join(scan.workspace.cache, f"centre_sweep_{key}.npz")
        if os.path.exists(path):
            d = np.load(path, allow_pickle=False)
            return {k: (d[k].item() if d[k].ndim == 0 else d[k]) for k in d.files} | {"spec": spec}, None
        jid = f"centre_sweep:{key}"
        with self.lock:
            job = self.jobs.get(jid)
            if job is None or job["state"] in ("failed", "cancelled"):
                job = {"id": jid, "kind": "centre_sweep", "state": "running", "done": 0, "total": len(spec["centres"]), "started": time.time(), "phase": "reading projections"}
                self.jobs[jid] = job

                def run():
                    try:
                        sino, ang = self._centre_row_sinogram(scan, spec)
                        job["phase"] = "reconstructing candidates"
                        res = centre.sweep_row(sino, ang, spec["centres"], filt=spec["filter"], pad_factor=spec["pad_factor"], metric=spec["metric"], bin=spec["bin"],
                                               n_mosaic=spec["n_mosaic"], refine=spec["refine"], progress=lambda d, t: job.update(done=d, total=t), cancelled=lambda: job["state"] == "cancelled")
                        tmp = path + ".tmp.npz"
                        np.savez(tmp, **{k: v for k, v in res.items()})
                        os.replace(tmp, path)
                        job["state"] = "done"
                    except Exception as e:                      # reported in the Status and in the panel
                        job.update(state="failed", error=f"{type(e).__name__}: {str(e)[:200]}")
                threading.Thread(target=run, daemon=True).start()
            if job["state"] == "done" and os.path.exists(path):
                return self._centre_sweep_or_job(scan, prm)
        return None, job

    def _analyze_centre(self, scan, given: dict) -> dict:
        method = given.get("method", "mirror")
        if method == "com":
            return centre.centre_of_mass(scan, given.get("row"))
        prm = self._centre_params({**given, "method": method})
        if method == "mirror":
            return self._mirror(scan, prm)
        res, job = self._centre_sweep_or_job(scan, prm)
        if res is None:
            if job["state"] == "failed":
                raise TomoHubError("job_failed", job.get("error", "the sweep failed"), "centre_sweep", "see the message; narrow the range or lower max_views")
            return {"computing": f"{job['phase']}: {job['done']}/{job['total']} candidates", "job": job["id"], "next": "call analyze again with the same parameters"}
        return {"method": "sweep", "best": res["best"], "best_candidate": res["best_candidate"], "at_edge": res["at_edge"], "row": res["spec"]["row"],
                "centres": [float(x) for x in res["centres"]], "scores": [round(float(x), 6) for x in res["scores"]], "metric": res["metric"], "bin": res["bin"],
                "n_views": res["n_views"], "filter": res["filter"], "pad_factor": res["pad_factor"], "candidates": res["spec"]["candidates"],
                "note": ("the best candidate is at the edge of the range: widen it before trusting this. " if res["at_edge"] else "") +
                        'a proposal; commit with scan_edit({"rotation_centre": {"column": %.2f, "method": "sweep", "evidence": "row %d, %s"}})' % (res["best"], res["spec"]["row"], res["metric"])}

    def _frame_stats_now(self, scan, mode):
        return stats.frame_stats(scan, mode, 4, cache_dir=scan.workspace.cache)

    def _frame_stats_or_job(self, scan, mode):
        """Cached frame statistics, or start them in the background and return (None, progress)."""
        path = stats.frame_cache_path(scan, mode, 4, scan.workspace.cache)
        if os.path.exists(path):
            return stats.frame_stats(scan, mode, 4, cache_dir=scan.workspace.cache), None
        jid = f"frame_stats:{scan.workspace.root}:{mode}:{self.token(scan)}"
        with self.lock:
            job = self.jobs.get(jid)
            if job is None or job["state"] in ("failed", "cancelled"):
                job = {"id": jid, "kind": "frame_stats", "state": "running", "done": 0, "total": scan.n, "started": time.time()}
                self.jobs[jid] = job

                def run():
                    try:
                        stats.frame_stats(scan, mode, 4, cache_dir=scan.workspace.cache, progress=lambda d, t: job.update(done=d))
                        job["state"] = "done"
                    except Exception as e:
                        job.update(state="failed", error=str(e)[:200])
                threading.Thread(target=run, daemon=True).start()
            if job["state"] == "done":
                return stats.frame_stats(scan, mode, 4, cache_dir=scan.workspace.cache), None
        return None, job

    # ------------------------------------------------------------------ scene
    def apply(self, patch: dict, author="agent", note="") -> dict:
        with self.lock:
            sp = (patch.get("panels") or {}) if isinstance(patch, dict) else {}
            for pid, p in sp.items():       # plot specs are checked here (they need the path guard)
                if isinstance(p, dict) and p.get("type") == "plot" or (isinstance(p, dict) and (p.get("params") or {}).get("spec")):
                    render.check_plot_spec((p.get("params") or {}).get("spec"), self.guard, f"panels.{pid}.params.spec")
            return self.scene.apply(patch, author, note)

    def undo(self, steps=1) -> int:
        with self.lock:
            return self.scene.undo(steps)

    def panel(self, pid) -> dict:
        p = self.scene.state["panels"].get(pid)
        if p is None:
            raise TomoHubError("no_panel", f"no panel {pid!r}", "panel", f"panels: {sorted(self.scene.state['panels'])}")
        return p

    # ------------------------------------------------------------------ images
    def _range_sample(self, scan, mode, flat):
        def make():                                   # read ONCE as counts; every Display mode is a pointwise function of that
            idx = np.linspace(0, scan.n - 1, min(RANGE_SAMPLE, scan.n)).astype(int)
            return scan.read_many(idx, "counts")[:, ::4, ::4]
        counts = self._bounded(("range-counts", self.token(scan)), make)
        return counts if mode == "counts" else display.apply(mode, counts, scan.dark[::4, ::4], scan.flat(flat)[::4, ::4])

    def resolve_range(self, rng, scan, mode, flat, default_pct=(1.0, 99.5)):
        if isinstance(rng, list):
            return float(rng[0]), float(rng[1])
        pct = tuple(rng["percentile"]) if isinstance(rng, dict) else default_pct
        lo, hi = np.percentile(self._range_sample(scan, mode, flat), pct)
        if hi <= lo:
            hi = lo + 1e-6
        return float(lo), float(hi)

    def current_image(self, scan=None):
        scan = scan or self.need_scan()
        g = self.scene.state["global"]
        return scan.image(g["projection"], g["mode"], g["flat"])

    def tile_u8(self, index, mode, flat, lo, hi) -> np.ndarray:
        """The windowed 8-bit image the browser canvas draws (window and colormap are applied client side to this)."""
        if _TEST_READ_DELAY:
            time.sleep(_TEST_READ_DELAY)          # test hook: simulates a slow disk (TOMOHUB_TEST_READ_DELAY_MS); never set in production
        a = self.need_scan().image(index, mode, flat)
        return np.clip((a - lo) * (255.0 / max(hi - lo, 1e-12)), 0, 255).astype(np.uint8)

    def _flag(self, scan, i):
        return ("EXCLUDED (not in Selection)", "red") if i not in set(scan.selected().tolist()) else None

    # ------------------------------------------------------------------ rendering
    def render_panel(self, pid, width=480, height=360, line=True, override: dict | None = None) -> render.Rendered:
        """`line=False` leaves the current-projection marker out of sinogram and statistics pictures (the browser draws it itself, so scrubbing never reloads the image).
        `override` replaces parameters for this picture only, without a Scene change (a slice panel's slider while it is being dragged)."""
        p = self.panel(pid)
        t, prm, g, size = p["type"], {**p["params"], **(override or {})}, self.scene.state["global"], (width, height)
        if t == "plot":
            if not prm["spec"]:
                return render.message(size, "empty plot: apply params.spec")
            return render.draw_plot(prm["spec"], self.guard, size)
        scan = self.scan
        if scan is None:
            return render.message(size, "no Scan loaded")
        if scan.n == 0 and t in PROJECTION_PANELS:
            return render.message(size, "this Workspace has no projections\n(Reconstruction-only: a %s panel needs a Scan)" % t)
        sel = set(scan.selected().tolist())
        unselected = sorted(set(range(scan.n)) - sel)
        i = g["projection"]
        ang = "" if scan.angles is None else f"  {scan.angles[i]:.2f} deg"
        if t == "projection":
            lo, hi = self.resolve_range(prm["range"], scan, g["mode"], g["flat"])
            img = scan.image(i, g["mode"], g["flat"])
            r = render.draw_image(img, size, f"projection {i}/{scan.n - 1}{ang}  [{g['mode']}]", lo, hi, prm["colormap"],
                                  scan.detector_mask if prm["show_mask"] else None, self._flag(scan, i))
            r.range = (lo, hi)
            return r
        if t == "sinogram":
            st = prm["projection_stride"]
            idx = np.arange(0, scan.n, st)
            row = prm["row"]       # the row is read once, as counts (the expensive part: every projection); switching Display mode or flat only re-applies the formula
            counts = self._bounded(("sino-counts", self.token(scan), row, st), lambda: stats.sinogram(scan, row, "counts", idx))
            sg = counts if g["mode"] == "counts" else display.apply(g["mode"], counts, scan.dark[row], scan.flat(g["flat"])[row])
            lo, hi = self.resolve_range(prm["range"], scan, g["mode"], g["flat"], (1.0, 99.0)) if prm["range"] is not None else map(float, np.percentile(sg, (1, 99)))
            r = render.draw_sinogram(sg, size, f"sinogram row {prm['row']} [{g['mode']}]" + (f", every {st}" if st > 1 else ""), lo, hi, prm["colormap"], idx, i if line else None,
                                     [u for u in unselected if u % st == 0] if prm["mark_unselected"] else [])
            r.range = (lo, hi)
            return r
        if t == "frame_stats":
            fs, job = self._frame_stats_or_job(scan, "counts")
            if fs is None:
                return render.message(size, f"computing frame statistics: {job['done']}/{job['total']} projections\n(reading every projection once; cached afterwards)")
            return render.draw_frame_stats(fs, prm["keys"], prm["log"], size, f"frame statistics [counts]", i if line else None, unselected if prm["mark_unselected"] else [])
        if t == "slice":
            return self._render_slice(scan, prm, size)
        if t == "viewer":
            return self._render_viewer(scan, prm, size)
        if t == "reproj":
            return self._render_reproj(scan, prm, size, line)
        if t == "spectrum":
            return self._render_spectrum(scan, prm, size)
        if t == "slice_error":
            return self._render_slice_error(scan, prm, size, line)
        if t in ("ortho", "volume3d"):
            return self._render_3d(scan, prm, size, t)
        if t == "movie":
            return self._render_movie(scan, prm, size)
        if t == "centre":
            committed = (scan.spec.get("rotation_centre") or {}).get("column")
            if prm["method"] == "mirror":
                try:
                    return render.draw_centre_mirror(self._mirror(scan, prm), size, "opposite-projection registration", committed)
                except TomoHubError as e:
                    return render.message(size, f"{e.message}\n{e.hint or ''}")
            try:
                res, job = self._centre_sweep_or_job(scan, prm)
            except TomoHubError as e:
                return render.message(size, f"{e.message}\n{e.hint or ''}")
            if res is None:
                if job["state"] == "failed":
                    return render.message(size, f"the sweep failed: {job.get('error')}")
                return render.message(size, f"centre sweep: {job['phase']}\n{job['done']}/{job['total']} candidates (cached afterwards)")
            sp = res["spec"]
            mir = self._cache.get(("mirror", self.token(scan), prm["rows"]))
            return render.draw_centre_sweep(res, size, f"row {sp['row']}, {len(sp['centres'])} candidates, {res['n_views']} views, bin {res['bin']}, {res['metric']}", committed,
                                            mir["centre"] if mir else None)
        raise TomoHubError("no_renderer", f"no renderer for {t}")

    # ------------------------------------------------------------------ 3D panels (M5c)
    MAX_SIDE_CPU, MAX_SIDE_GPU = 256, 512

    def _gl_max_side(self, given):
        if given:
            return int(given)
        info = self.gl.info or self.gl.backend()
        gpu = "NVIDIA" in str(info.get("renderer", "")) or "Tesla" in str(info.get("renderer", "")) or "A100" in str(info.get("renderer", ""))
        return self.MAX_SIDE_GPU if gpu else self.MAX_SIDE_CPU

    def _level_for_3d(self, ws, rid, max_side):
        """(level, path of its .npy, shape): the finest level whose largest side is at most max_side. Level 0 is volume.npy; the pyramid's levels are used when they exist; when
        even the coarsest is too big (or the pyramid is not built), further halvings of the coarsest available level are made once and kept in `view3d/` (small data: at most
        a pyramid tile's worth per side)."""
        rdir = recons.recon_dir(ws, rid)
        vol = recons.open_volume(ws, rid)
        if max(vol.shape) <= max_side:
            return 0, os.path.join(rdir, "volume.npy"), tuple(vol.shape)
        pm = self.ensure_pyramid(ws, rid)
        shapes = {l["level"]: tuple(l["shape"]) for l in pm.get("levels") or []}
        have = sorted(k for k in (pm.get("done_levels") or []) if k)
        for k in have:
            if max(shapes.get(k, (1 << 30,))) <= max_side:
                return k, os.path.join(pyramid.pyramid_dir(rdir), f"L{k}.npy"), shapes[k]
        if have:
            k = have[-1]
            base = np.load(os.path.join(pyramid.pyramid_dir(rdir), f"L{k}.npy"), mmap_mode="r")
        elif pm.get("state") == "done" or max(vol.shape) <= 1024:          # a small volume has no pyramid levels beyond 0
            k, base = 0, vol
        else:
            raise TomoHubError("pyramid_not_ready", f"the pyramid of {rid} is not built yet and the volume is {max(vol.shape)} voxels wide", "max_side",
                               f"pyramid state: {pm.get('state')}; wait for it, or raise max_side to at least {max(vol.shape)}")
        if max(base.shape) > 1024:
            raise TomoHubError("pyramid_not_ready", f"the coarsest finished level of {rid} is still {max(base.shape)} voxels wide", "max_side", "wait for the pyramid to finish or raise max_side")
        os.makedirs(os.path.join(rdir, "view3d"), exist_ok=True)
        cur = np.asarray(base, np.float32)
        while max(cur.shape) > max_side and min(cur.shape) > 1:
            cur = pyramid.halve(cur)
            k += 1
            path = os.path.join(rdir, "view3d", f"L{k}.npy")
            if not os.path.exists(path) or os.path.getmtime(path) < os.path.getmtime(os.path.join(rdir, "volume.npy")):
                np.save(path, cur)
        return k, os.path.join(rdir, "view3d", f"L{k}.npy"), tuple(cur.shape)

    def ortho_plane(self, rid, axis, index, max_side):
        """One axial / coronal / sagittal plane of a Volume for the browser's own 3D drawing: from the finest level of at most `max_side` voxels, 16-bit over the pyramid's
        quantisation range. Returns (uint16 array, level, qlo, qhi); `index` is in level-0 voxels."""
        scan = self.need_scan()
        ws = scan.workspace.root
        if axis not in ("z", "y", "x"):
            raise TomoHubError("bad_axis", f"axis {axis!r}", "axis", "use z, y or x")
        rid, vol, meta = self._volume_for(scan, rid)
        if vol is None:
            raise TomoHubError("no_recon", "no finished Reconstruction yet", "recon", "run_job reconstruct first")
        k, path, shape = self._level_for_3d(ws, rid, int(max_side))
        arr = np.load(path, mmap_mode="r")
        ax = {"z": 0, "y": 1, "x": 2}[axis]
        i = min(max(int(index) >> k, 0), arr.shape[ax] - 1)
        plane = np.asarray(arr[i] if ax == 0 else arr[:, i, :] if ax == 1 else arr[:, :, i], np.float32)
        pm = self.ensure_pyramid(ws, rid)
        qlo, qhi = pm.get("qlo"), pm.get("qhi")
        if qlo is None or qhi is None:
            qlo, qhi = (meta.get("range") or (float(plane.min()), float(plane.max() + 1e-9)))
        return pyramid.quantise(plane, qlo, qhi), k, float(qlo), float(qhi)

    def volume_u8(self, rid, max_side, lo, hi):
        """A small copy of a Volume for the browser's volume rendering: the finest level of at most `max_side` voxels, 8-bit over [lo, hi]. Returns (uint8 array (z, y, x), level, rid)."""
        scan = self.need_scan()
        ws = scan.workspace.root
        rid, vol, meta = self._volume_for(scan, rid)
        if vol is None:
            raise TomoHubError("no_recon", "no finished Reconstruction yet", "recon", "run_job reconstruct first")
        k, path, shape = self._level_for_3d(ws, rid, int(max_side))
        if lo is None or hi is None:
            lo, hi = meta.get("range") or (0.0, 1.0)
        a = np.asarray(np.load(path, mmap_mode="r"), np.float32)
        return np.rint(np.clip((a - lo) / max(hi - lo, 1e-30), 0, 1) * 255).astype(np.uint8), k, rid

    BLOCK_MAX_VOXELS = 17_000_000                   # about 256^3: what one detail request of the browser's volume rendering may be

    def volume_block(self, rid, level, box, lo, hi):
        """A block of one pyramid level as 8 bits over [lo, hi], for finer detail where the browser's volume rendering is zoomed. `box` = [z0, z1, y0, y1, x0, x1] in that
        level's voxels. Slices are read in parallel (shared storage). Returns (uint8 array (z, y, x), rid)."""
        scan = self.need_scan()
        ws = scan.workspace.root
        rid, vol, meta = self._volume_for(scan, rid)
        if vol is None:
            raise TomoHubError("no_recon", "no finished Reconstruction yet", "recon", "run_job reconstruct first")
        _, pm, levels = self._level_arrays(ws, rid)
        if level not in levels:
            raise TomoHubError("level_not_ready", f"level {level} of {rid} is not built yet", "level", "the coarse volume is shown meanwhile")
        arr = levels[level]
        if len(box) != 6:
            raise TomoHubError("bad_box", f"box {box}", "box", "use z0,z1,y0,y1,x0,x1")
        z0, z1, y0, y1, x0, x1 = (int(v) for v in box)
        if not (0 <= z0 < z1 <= arr.shape[0] and 0 <= y0 < y1 <= arr.shape[1] and 0 <= x0 < x1 <= arr.shape[2]):
            raise TomoHubError("bad_box", f"box {box} outside level {level} {tuple(arr.shape)}", "box", "use z0,z1,y0,y1,x0,x1 inside the level")
        if (z1 - z0) * (y1 - y0) * (x1 - x0) > self.BLOCK_MAX_VOXELS:
            raise TomoHubError("bad_box", f"box of {(z1 - z0) * (y1 - y0) * (x1 - x0)} voxels", "box", f"at most {self.BLOCK_MAX_VOXELS}")
        out = np.empty((z1 - z0, y1 - y0, x1 - x0), np.uint8)
        scale = 255.0 / max(hi - lo, 1e-30)

        def read(i):
            out[i - z0] = np.rint(np.clip((np.array(arr[i, y0:y1, x0:x1], np.float32) - lo) * scale, 0, 255)).astype(np.uint8)
        with ThreadPoolExecutor(8) as readers:
            list(readers.map(read, range(z0, z1)))
        return out, rid

    def _render_3d(self, scan, prm, size, kind):
        ws = scan.workspace.root
        cursor, windows, rng, cmap, recon_id = prm.get("cursor"), None, prm["range"], prm["colormap"], prm["recon"]
        if kind == "ortho" and prm.get("viewer"):
            vp = self.scene.state["panels"].get(prm["viewer"])
            if vp is None or vp["type"] != "viewer":
                return render.message(size, f"{prm['viewer']!r} is not a Slice viewer panel")
            vpp = vp["params"]
            recon_id, cursor = vpp["recon"], vpp["cursor"]
            cmap = vpp["colormap"] if cmap == "viewer" else cmap
            rng = vpp["range"] if isinstance(vpp["range"], list) else rng
            windows = vpp.get("visible")
        cmap = "gray" if cmap == "viewer" else cmap
        rid, vol, meta = self._volume_for(scan, recon_id)
        if vol is None:
            return render.message(size, "no finished Reconstruction yet")
        try:
            max_side = self._gl_max_side(prm["max_side"])
            k, path, shape = self._level_for_3d(ws, rid, max_side)
        except TomoHubError as e:
            return render.message(size, f"{e.message}\n{e.hint}")
        lo, hi = (float(rng[0]), float(rng[1])) if isinstance(rng, list) else tuple(meta.get("range") or (0.0, 1.0))
        from matplotlib import colormaps
        lut = (colormaps[cmap](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8).tolist()
        title = f"{rid}  level {k} {tuple(shape)}"
        req = {"op": kind if kind == "ortho" else "volume", "volume": path, "scale": 2 ** k, "range": [lo, hi], "lut": lut, "size": list(size), "camera": prm["camera"] or {},
               "title": title, "background": prm["background"]}
        if kind == "ortho":
            req.update(cursor=list(cursor) if cursor else [s // 2 for s in vol.shape], windows=windows or {})
        else:
            req.update(mode=prm["mode"], opacity=prm["opacity"], threshold=prm["threshold"], levels=prm["levels"])
        try:
            if prm["display"] == "curtain":                      # the same picture of both Volumes (one camera, one colour range), composed at the divider
                self.volume_meta(rid, prm["against"], "curtain")          # raises no_against / no_recon / grid_mismatch with hints
                kb, path_b, _ = self._level_for_3d(ws, prm["against"], max_side)
                req["title"] = title = f"{rid} | {prm['against']}  level {k} {tuple(shape)}"
                png, info = self.gl.request(req)
                png_b, info_b = self.gl.request({**req, "volume": path_b, "scale": 2 ** kb})
                png = render.curtain_png(png, png_b, prm["split"], (rid, prm["against"]))
                info = {"seconds": round((info.get("seconds") or 0) + (info_b.get("seconds") or 0), 3)}
            else:
                png, info = self.gl.request(req)
        except TomoHubError as e:
            return render.message(size, f"{e.message}\n{e.hint}")
        r = render.Rendered(png, size)
        r.range, r.info = (lo, hi), {"level": k, "shape": list(shape), "seconds": info.get("seconds"), "camera": prm["camera"] or {}}
        return r

    def _movie_for(self, scan, mid):
        ws = scan.workspace.root
        ms = [m for m in movie_mod.list_movies(ws) if m["state"] == "done"]
        if mid is None:
            return ms[-1] if ms else None
        return next((m for m in movie_mod.list_movies(ws) if m["id"] == mid), None)

    def _render_movie(self, scan, prm, size):
        """A movie panel as a picture (what a snapshot shows): its first frame, or a message while it is not finished."""
        m = self._movie_for(scan, prm["movie"])
        if m is None:
            return render.message(size, "no finished movie yet\n(run_job movie, then watch jobs)" if prm["movie"] is None else f"no movie {prm['movie']!r}")
        if m["state"] != "done":
            return render.message(size, f"movie {m['id']}: {m['state']} {m['done']}/{m['frames']} frames" + (f"\n{m['error']}" if m.get("error") else ""))
        from PIL import Image
        import io
        im = Image.open(os.path.join(movie_mod.movie_dir(scan.workspace.root, m["id"]), "poster.png")).convert("RGB")
        im.thumbnail((size[0], size[1] * 4))
        buf = io.BytesIO()
        im.save(buf, "PNG")
        r = render.Rendered(buf.getvalue(), im.size)
        r.info = {"movie": m["id"], "frames": m["frames"], "fps": m["fps"]}
        return r

    # ------------------------------------------------------------------ per-slice differences of two Reconstructions (M5b)
    def _slice_error_ids(self, scan, prm):
        """(a, b, viewer panel or None): explicit ids, else the linked viewer's pair, else the two newest finished Reconstructions."""
        ws = scan.workspace.root
        vp = None
        if prm.get("viewer"):
            vp = self.scene.state["panels"].get(prm["viewer"])
            if vp is None or vp["type"] != "viewer":
                raise TomoHubError("no_panel", f"{prm['viewer']!r} is not a Slice viewer panel", "viewer", f"viewers: {[k for k, q in self.scene.state['panels'].items() if q['type'] == 'viewer']}")
        done = [r["id"] for r in recons.finished(ws)]
        a, b = prm.get("a"), prm.get("b")
        if vp is not None and vp["params"]["display"] != "a" and vp["params"]["against"]:
            a, b = a or vp["params"]["recon"] or (done[-1] if done else None), b or vp["params"]["against"]
        if a is None or b is None:
            if len(done) < 2:
                raise TomoHubError("no_recon", "two finished Reconstructions are needed", "a", f"finished ids: {done}")
            a, b = a or done[-2], b or done[-1]
        return a, b, vp

    def _slice_profile(self, scan, a, b):
        """Per axial slice: RMS of a - b, that over the std of a's slice, and the slice correlation; from the pyramid's first level (half the slices) when both have it."""
        ws = scan.workspace.root
        ra, va, _ = self._volume_for(scan, a)
        rb, vb, _ = self._volume_for(scan, b)
        if va is None or vb is None:
            raise TomoHubError("no_recon", "both Reconstructions must be finished", "a", f"ids: {[r['id'] for r in recons.finished(ws)]}")
        if tuple(va.shape) != tuple(vb.shape):
            raise TomoHubError("grid_mismatch", f"{a} is {tuple(va.shape)} and {b} is {tuple(vb.shape)}: they do not share a Grid", "b", "compare Reconstructions with the same rows, binning and detector width")
        key = ("sliceprofile", ws, a, b, os.path.getmtime(os.path.join(recons.recon_dir(ws, a), "volume.npy")), os.path.getmtime(os.path.join(recons.recon_dir(ws, b), "volume.npy")))
        with self.lock:
            if key in self._cache:
                return self._cache[key]
        pa, pb = self._pyramid_meta(ws, a), self._pyramid_meta(ws, b)
        k = 1 if 1 in pa.get("done_levels", []) and 1 in pb.get("done_levels", []) else 0
        A = np.asarray(pyramid.open_levels(recons.recon_dir(ws, a), pa)[k] if k else va[::2, ::2, ::2], np.float32)
        B = np.asarray(pyramid.open_levels(recons.recon_dir(ws, b), pb)[k] if k else vb[::2, ::2, ::2], np.float32)
        n = A.shape[0]
        d = (A - B).reshape(n, -1)
        Af, Bf = A.reshape(n, -1), B.reshape(n, -1)
        rms = np.sqrt((d ** 2).mean(axis=1))
        sa = Af.std(axis=1)
        am, bm = Af - Af.mean(axis=1, keepdims=True), Bf - Bf.mean(axis=1, keepdims=True)
        corr = (am * bm).sum(axis=1) / np.maximum(np.sqrt((am ** 2).sum(axis=1) * (bm ** 2).sum(axis=1)), 1e-30)
        step = 2 ** (k + 1) if not k else 2 ** k             # level 0 was decimated by 2 above; level k averages 2^k slices
        res = {"a": a, "b": b, "z": ((np.arange(n) + 0.5) * step - 0.5).tolist(), "rms": rms.tolist(), "relative": (rms / np.maximum(sa, 1e-30)).tolist(), "correlation": corr.tolist(),
               "computed_on": f"pyramid level {k}" if k else "every second voxel of level 0", "shape": list(va.shape)}
        with self.lock:
            self._cache[key] = res
        return res

    def _render_slice_error(self, scan, prm, size, line=True):
        try:
            a, b, vp = self._slice_error_ids(scan, prm)
            pr = self._slice_profile(scan, a, b)
        except TomoHubError as e:
            return render.message(size, f"{e.message}\n{e.hint}")
        m = prm["metric"]
        ylabel = {"rms": "RMS of a - b per slice", "relative": "RMS / std of a's slice", "correlation": "correlation of the two slices"}[m]
        cur = None
        if vp is not None and line:
            c = vp["params"]["cursor"]
            cur = c[0] if c else pr["shape"][0] // 2
        return render.draw_reproj_curve([(f"{a} vs {b}", pr["z"], pr[m], "#1f77b4", "-")], size, f"{a} - {b} per axial slice ({pr['computed_on']})", "axial slice (detector row, binned)", cur, (), ylabel)

    def _slice_error_click(self, p, fx, fy, r):
        d = r.to_data(fx, fy, "stats")
        vid = p["params"]["viewer"]
        if d is None or not vid:
            return None
        scan = self.need_scan()
        vp = self.scene.state["panels"][vid]
        rid, vol, _ = self._volume_for(scan, vp["params"]["recon"])
        cur = list(vp["params"]["cursor"] or [s // 2 for s in vol.shape])
        cur[0] = int(np.clip(round(d[0]), 0, vol.shape[0] - 1))
        return {"panels": {vid: {"params": {"cursor": cur}}}}

    # ------------------------------------------------------------------ spectra (M5)
    SPECTRUM_COLOURS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]
    BANDS = [(0.0, 0.1), (0.1, 0.25), (0.25, 0.4), (0.4, 0.5)]

    def _spectra(self, scan, rids, against, n_slices, nbins, align=False):
        """Power spectra of every named Reconstruction and the ring correlation of each with `against`, from the same axial slices of all of them (cached)."""
        ws = scan.workspace.root
        done = {r["id"] for r in recons.finished(ws)}
        rids = list(rids) if rids else [r["id"] for r in recons.finished(ws)][-6:]
        for r in rids:
            if r not in done:
                raise TomoHubError("no_recon", f"{r!r} is not a finished Reconstruction", "recons", f"finished ids: {sorted(done)}")
        if not rids:
            raise TomoHubError("no_recon", "no finished Reconstruction yet", "recons", "run_job reconstruct first")
        against = against or rids[0]
        if against not in rids:
            rids = [against] + rids
        vols = {r: recons.open_volume(ws, r) for r in rids}
        shapes = {tuple(v.shape) for v in vols.values()}
        if len(shapes) != 1:
            raise TomoHubError("grid_mismatch", f"the Reconstructions have different shapes {sorted(shapes)}", "recons", "spectra are compared on the same Grid: same rows, binning and size")
        nz = next(iter(shapes))[0]
        zs = np.unique(np.linspace(0.1 * (nz - 1), 0.9 * (nz - 1), min(n_slices, nz)).round().astype(int))
        key = ("spectra", ws, tuple(rids), against, tuple(os.path.getmtime(os.path.join(recons.recon_dir(ws, r), "volume.npy")) for r in rids), tuple(zs.tolist()), nbins, bool(align))

        def compute():
            sl = {r: [np.asarray(vols[r][int(z)], np.float32) for z in zs] for r in rids}
            out = {"rids": rids, "against": against, "z": zs.tolist(), "power": {}, "corr": {}, "shift": {}, "align": bool(align)}
            for r in rids:
                out["power"][r] = fourier.radial_spectrum(sl[r], nbins)
                if r != against:
                    sh = fourier.estimate_shift(sl[against], sl[r])
                    out["shift"][r] = sh
                    out["corr"][r] = fourier.ring_correlation(sl[against], sl[r], nbins, shift=sh if align else None)
            return out
        return self._bounded(key, compute)

    def _render_spectrum(self, scan, prm, size):
        try:
            sp = self._spectra(scan, prm["recons"], prm["against"], prm["slices"], prm["bins"], prm["align"])
        except TomoHubError as e:
            return render.message(size, f"{e.message}\n{e.hint}")
        cols = self.SPECTRUM_COLOURS
        if prm["show"] == "power":
            series = [(r, sp["power"][r]["frequency"], np.maximum(sp["power"][r]["power"], 1e-30), cols[i % len(cols)]) for i, r in enumerate(sp["rids"])]
            return render.draw_spectrum(series, size, f"power spectrum, {len(sp['z'])} axial slices", "mean |F|^2 per ring (log)", True)
        series = [(f"{r} vs {sp['against']}", sp["corr"][r]["frequency"], sp["corr"][r]["correlation"], cols[(i + 1) % len(cols)]) for i, r in enumerate(sp["rids"]) if r != sp["against"]]
        if not series:
            return render.message(size, "correlation needs two Reconstructions\n(recons: [\"r1\", \"r2\"])")
        return render.draw_spectrum(series, size, f"ring correlation with {sp['against']}{' after removing the shift' if sp['align'] else ''}, {len(sp['z'])} axial slices", "Fourier ring correlation", False, [(0.5, "0.5"), (0.143, "0.143")], (-1.05, 1.05))

    def _analyze_spectrum(self, scan, given: dict) -> dict:
        """Radial power spectrum and ring correlation of Reconstructions: per-band mean power (and the ratio to `against`), the noise floor (mean power in the top band),
        the frequencies at which the correlation with `against` falls below 0.5 and 0.143, and the curves thinned to 48 points. These are agreements between
        Reconstructions of one Scan, not resolution measures against a truth."""
        bad = set(given) - {"recons", "against", "slices", "bins", "align"}
        if bad:
            raise TomoHubError("unknown_parameter", f"unknown parameters {sorted(bad)}", "params", "use recons, against, slices, bins, align")
        sp = self._spectra(scan, given.get("recons"), given.get("against"), int(given.get("slices", 16)), int(given.get("bins", 128)), bool(given.get("align", False)))
        f = sp["power"][sp["against"]]["frequency"]
        thin = np.unique(np.linspace(0, len(f) - 1, 48).round().astype(int))

        def band(y, lo, hi):
            m = (f >= lo) & (f < hi + (1e-9 if hi >= 0.5 else 0))
            return float(np.mean(y[m]))
        ref = sp["power"][sp["against"]]["power"]
        out = {"against": sp["against"], "slices_z": sp["z"], "bands": [list(b) for b in self.BANDS], "recons": {}}
        for r in sp["rids"]:
            pw = sp["power"][r]["power"]
            e = {"power_per_band": [band(pw, *b) for b in self.BANDS], "power_ratio_to_against": [band(pw, *b) / max(band(ref, *b), 1e-30) for b in self.BANDS],
                 "noise_floor": band(pw, 0.4, 0.5), "frequency": [float(f[i]) for i in thin], "power": [float(pw[i]) for i in thin]}
            if r != sp["against"]:
                c = sp["corr"][r]["correlation"]
                e["shift_yx_voxels"] = [round(v, 3) for v in sp["shift"][r]]
                e["aligned"] = sp["align"]
                e["correlation_per_band"] = [band(c, *b) for b in self.BANDS]
                e["frequency_where_correlation_below_0.5"] = fourier.crossing(f, c, 0.5)
                e["frequency_where_correlation_below_0.143"] = fourier.crossing(f, c, 0.143)
                e["correlation"] = [float(c[i]) for i in thin]
            out["recons"][r] = e
        out["note"] = "agreement between Reconstructions of one Scan per spatial frequency (cycles per voxel), not a resolution against a truth; with align false a translation between them (a rotation-centre difference) shows as anti-correlation at high frequencies"
        return out

    def _analyze_reprojection(self, scan, given: dict) -> dict:
        """Numbers of a finished re-projection: overall / used / not-used RMS, relative RMS, gain, the worst projections and rows; with `against`, the same for a second
        Reconstruction and the ratio of their RMS (the centre check: the lower one explains the data better, with the caveat that this is not held out)."""
        bad = set(given) - {"recon", "against", "top"}
        if bad:
            raise TomoHubError("unknown_parameter", f"unknown parameters {sorted(bad)}", "params", "use recon, against, top")
        top = int(given.get("top", 8))

        def one(rid):
            r, st = self._reproj_for(scan, rid)
            if st is None:
                raise TomoHubError("no_reprojection", f"{rid or 'no Reconstruction'} has no finished re-projection", "recon", "start one with run_job(reproject, {recon: ...}) and wait for it")
            pv = st["per_view"]
            order = np.argsort(pv["rms"])[::-1][:top]
            return {"recon": r, "recon_centre": st["recon_centre"], "overall": st["overall"], "used": st["used"], "not_used": st["not_used"], "n_views": st["n_views"], "backend": st["backend"],
                    "worst_projections": [{"index": pv["index"][j], "angle": pv["angle"][j], "rms": pv["rms"][j], "used": pv["used"][j]} for j in order],
                    "worst_rows": [{"row": int(j), "rms": st["per_row"]["rms"][j]} for j in np.argsort(st["per_row"]["rms"])[::-1][:top]],
                    "gain_range_over_views": [min(pv["gain"]), max(pv["gain"])]}
        out = {**one(given.get("recon")), "caveat": reproject.CAVEAT}
        if given.get("against"):
            b = one(given["against"])
            out["against"] = b
            out["rms_ratio_recon_over_against"] = out["overall"]["rms"] / max(b["overall"]["rms"], 1e-30)
            out["rms_centred_ratio_recon_over_against"] = out["overall"]["rms_centred"] / max(b["overall"]["rms_centred"], 1e-30)
        return out

    def _reproj_for(self, scan, rid):
        """(rid, stats) of the named Reconstruction's re-projection, or of the newest one that has one; (None, None) if there is none finished."""
        ws = scan.workspace.root
        ids = [rid] if rid else [r["id"] for r in reversed(recons.list_recons(ws))]
        for i in ids:
            rdir = recons.recon_dir(ws, i)
            if reproject.read_status(rdir).get("state") == "done":
                st = reproject.read_stats(rdir)
                if st:
                    return i, st
        return None, None

    def _render_reproj(self, scan, prm, size, line=True):
        g = self.scene.state["global"]
        rid, st = self._reproj_for(scan, prm["recon"])
        if st is None:
            ws = scan.workspace.root
            what = prm["recon"] or "any Reconstruction"
            s = reproject.read_status(recons.recon_dir(ws, prm["recon"])) if prm["recon"] else {"state": "none"}
            if s.get("state") in ("running", "queued"):
                return render.message(size, f"re-projecting {prm['recon']}: {s.get('done_rows') or 0}/{s.get('total_rows') or '?'} rows")
            return render.message(size, f"no re-projection of {what} yet\n(run_job reproject, then watch jobs)")
        show = prm["show"]
        pv = st["per_view"]
        used_n = sum(pv["used"])
        unused = [i for i, u in zip(pv["index"], pv["used"]) if not u] if prm["mark_unused"] else []
        o = st["overall"]
        head = f"{rid}: RMS {o['rms']:.4f} ({100 * o['relative_rms']:.1f} %), offset {o['mean']:+.4f}, without offset {o['rms_centred']:.4f} ({100 * o['relative_rms_centred']:.1f} %)"
        if st["not_used"]:
            head += f"  |  unused views RMS {st['not_used']['rms']:.4f}"
        other = None
        if prm["against"] and show != "image":
            oid, ost = self._reproj_for(scan, prm["against"])
            if ost is None:
                return render.message(size, f"{prm['against']} has no finished re-projection")
            other = (oid, ost)
        if show == "views":
            series = [(rid, pv["index"], pv["rms"], "#1f77b4", "-"), (f"{rid} without offset", pv["index"], pv["rms_centred"], "#2ca02c", "-"), ("|offset|", pv["index"], np.abs(pv["mean"]), "#7f7f7f", ":")]
            if other:
                series.insert(1, (other[0], other[1]["per_view"]["index"], other[1]["per_view"]["rms"], "#ff7f0e", "--"))
            return render.draw_reproj_curve(series, size, head, "projection", g["projection"] if line else None, unused)
        if show == "rows":
            series = [(rid, list(range(len(st["per_row"]["rms"]))), st["per_row"]["rms"], "#1f77b4", "-")]
            if other:
                series.append((other[0], list(range(len(other[1]["per_row"]["rms"]))), other[1]["per_row"]["rms"], "#ff7f0e", "--"))
            return render.draw_reproj_curve(series, size, head, "reconstructed row (z)")
        if show == "columns":
            series = [(rid, list(range(len(st["per_column"]["rms"]))), st["per_column"]["rms"], "#1f77b4", "-"), (f"{rid} measured", list(range(len(st["per_column"]["rms"]))),
                       st["per_column"]["measured_rms"], "#7f7f7f", ":")]
            if other:
                series.insert(1, (other[0], list(range(len(other[1]["per_column"]["rms"]))), other[1]["per_column"]["rms"], "#ff7f0e", "--"))
            return render.draw_reproj_curve(series, size, head, "detector column (binned)")
        # image
        i = g["projection"] if prm["view"] is None else int(prm["view"])
        if i not in pv["index"]:
            return render.message(size, f"projection {i} is not in this re-projection ({used_n} used of {len(pv['index'])} views)")
        k = pv["index"].index(i)
        arrays = reproject.open_arrays(recons.recon_dir(scan.workspace.root, rid))
        res = np.asarray(arrays[0][k], np.float32)
        fit = None if arrays[1] is None else np.asarray(arrays[1][k], np.float32)
        meas = None if fit is None else fit + res
        ref = meas if meas is not None else res
        rng = prm["range"]
        lo, hi = (float(rng[0]), float(rng[1])) if isinstance(rng, list) else tuple(map(float, np.percentile(ref, (1.0, 99.5))))
        rlim = prm["residual_range"] or max(4.0 * float(np.sqrt((res ** 2).mean())), 1e-6)
        flag = None if pv["used"][k] else ("NOT USED by the Recipe: held out", "#d62728")
        ang = pv["angle"][k]
        r = render.draw_reproj_image(meas, fit, res, size, f"projection {i}  {ang:.2f} deg  RMS {pv['rms'][k]:.4f}", (lo, hi), rlim, prm["colormap"], flag)
        r.range = (lo, hi)
        return r

    def snapshot(self, pid, width=480, height=360, line=True, override=None):
        if not (64 <= width <= 1600 and 64 <= height <= 1600):
            raise TomoHubError("bad_size", "width and height must be 64..1600", "size", "default 480x360")
        return self.render_panel(pid, width, height, line, override), self.panel(pid)

    def click(self, pid, fx, fy) -> dict | None:
        """A click on a panel's picture (fractions of the image) -> the patch it means: stats and sinogram panels set the current projection."""
        p = self.panel(pid)
        r = self.render_panel(pid, 480, 360)
        n = self.need_scan().n
        if p["type"] == "frame_stats":
            d = r.to_data(fx, fy, "stats")
            return None if d is None else {"global": {"projection": int(np.clip(round(d[0]), 0, n - 1))}}
        if p["type"] == "sinogram":
            d = r.to_data(fx, fy, "sino")
            return None if d is None else {"global": {"projection": int(np.clip(round(d[1]), 0, n - 1))}}
        if p["type"] == "reproj" and p["params"]["show"] == "views":
            d = r.to_data(fx, fy, "stats")
            return None if d is None else {"global": {"projection": int(np.clip(round(d[0]), 0, n - 1))}}
        if p["type"] == "slice_error":
            return self._slice_error_click(p, fx, fy, r)
        return None

    # ------------------------------------------------------------------ numbers instead of pictures
    def probe(self, pid, target: dict) -> dict:
        p = self.panel(pid)
        scan = self.need_scan(projections=p["type"] in PROJECTION_PANELS)
        i = int(target.get("projection", self.scene.state["global"]["projection"]))
        if scan.n and not 0 <= i < scan.n:
            raise TomoHubError("index_out_of_range", f"projection {i} outside 0..{scan.n - 1}", "target.projection", f"use 0..{scan.n - 1}")
        if p["type"] == "projection":
            r, c = target.get("pixel", [None, None])
            if r is None or not (0 <= r < scan.shape[0] and 0 <= c < scan.shape[1]):
                raise TomoHubError("bad_target", "projection probe needs target.pixel = [row, col] inside the detector", "target.pixel", f"rows 0..{scan.shape[0] - 1}, cols 0..{scan.shape[1] - 1}")
            raw = scan.raw(i)
            d, f = scan.dark[r, c], scan.flat(self.scene.state["global"]["flat"])[r, c]
            return {"projection": i, "pixel": [r, c], "raw_counts": float(raw[r, c]), "dark": float(d), "flat": float(f),
                    "corrected": float(display.corrected(raw[r:r + 1, c:c + 1], d, f)[0, 0]), "attenuation": float(display.attenuation(raw[r:r + 1, c:c + 1], d, f)[0, 0]),
                    "in_detector_mask": bool(scan.detector_mask[r, c]), "in_selection": i in set(scan.selected().tolist())}
        if p["type"] in ("frame_stats", "sinogram"):
            fs, job = self._frame_stats_or_job(scan, "counts")
            if fs is None:
                return {"computing": f"{job['done']}/{job['total']}"}
            return {"projection": i, **{k: float(fs[k][i]) for k in ("mean", "p50", "p95", "p99", "p999", "max", "max_over_p99")}, "in_selection": i in set(scan.selected().tolist())}
        raise TomoHubError("bad_target", f"cannot probe a {p['type']} panel", "panel", "probe a projection, frame_stats or sinogram panel")

    def describe(self, pid) -> dict:
        p = self.panel(pid)
        scan = self.need_scan(projections=p["type"] in PROJECTION_PANELS)
        g = self.scene.state["global"]
        if p["type"] == "projection":
            img = scan.image(g["projection"], g["mode"], g["flat"])
            lo, hi = self.resolve_range(p["params"]["range"], scan, g["mode"], g["flat"])
            q = np.percentile(img, [0.1, 1, 5, 25, 50, 75, 95, 99, 99.9])
            return {"projection": g["projection"], "mode": g["mode"], "range_used": [lo, hi], "min": float(img.min()), "max": float(img.max()), "mean": float(img.mean()),
                    "percentiles": dict(zip(["0.1", "1", "5", "25", "50", "75", "95", "99", "99.9"], map(float, q))), "detector_mask_fraction": float(scan.detector_mask.mean()),
                    "in_selection": g["projection"] in set(scan.selected().tolist())}
        if p["type"] == "frame_stats":
            fs, job = self._frame_stats_or_job(scan, "counts")
            if fs is None:
                return {"computing": f"{job['done']}/{job['total']}"}
            return {"outliers": {k: stats.outlier_frames(fs, k, 6.0)["indices"] for k in ("mean", "p99", "max")}, "n_projections": scan.n, "note": "proposals only"}
        if p["type"] == "sinogram":
            return {"row": p["params"]["row"], "stride": p["params"]["projection_stride"], "unselected": sorted(set(range(scan.n)) - set(scan.selected().tolist()))[:200]}
        if p["type"] == "centre":
            return self._analyze_centre(scan, dict(p["params"]))
        if p["type"] == "reproj":
            rid, st = self._reproj_for(scan, p["params"]["recon"])
            if st is None:
                return {"recon": None, "note": "no finished re-projection; run_job reproject"}
            pv = st["per_view"]
            order = np.argsort(pv["rms"])[::-1][:10]
            return {"recon": rid, "recon_centre": st["recon_centre"], "overall": st["overall"], "used": st["used"], "not_used": st["not_used"], "caveat": st["caveat"],
                    "worst_projections": [{"index": pv["index"][j], "rms": pv["rms"][j], "used": pv["used"][j]} for j in order],
                    "worst_rows": [int(j) for j in np.argsort(st["per_row"]["rms"])[::-1][:5]], "n_views": st["n_views"], "shape": st["shape"]}
        if p["type"] == "movie":
            m = self._movie_for(scan, p["params"]["movie"])
            if m is None:
                return {"movie": None, "note": "no finished movie yet"}
            return {**m, "path": movie_mod.output_path(movie_mod.movie_dir(scan.workspace.root, m["id"])), "duration_seconds": round(m["frames"] / m["fps"], 1)}
        if p["type"] in ("ortho", "volume3d"):
            return {"renderer": self.gl.backend() or {"error": self.gl.error or "unavailable"}, "last_render_seconds": self.gl.last_seconds,
                    "max_side_default": self._gl_max_side(None) if self.gl.info else None, **{k: p["params"][k] for k in ("camera", "recon", "display", "against", "split")}}
        if p["type"] == "slice_error":
            a, b, vp = self._slice_error_ids(scan, p["params"])
            pr = self._slice_profile(scan, a, b)
            v = np.asarray(pr[p["params"]["metric"]])
            order = np.argsort(v)[::(1 if p["params"]["metric"] == "correlation" else -1)][:5]
            return {"a": a, "b": b, "metric": p["params"]["metric"], "computed_on": pr["computed_on"], "min": float(v.min()), "max": float(v.max()), "mean": float(v.mean()),
                    "worst_slices": [{"z": round(pr["z"][j]), "value": float(v[j])} for j in order], "viewer": p["params"]["viewer"]}
        if p["type"] == "viewer":
            rid, vol, meta = self._volume_for(scan, p["params"]["recon"])
            if vol is None:
                return {"recon": None, "note": "no finished Reconstruction yet"}
            cur, planes = self._viewer_planes(vol, p["params"]["cursor"])
            return {"recon": rid, "shape": list(vol.shape), "cursor": list(cur), "views": p["params"]["views"], "volume_range": meta.get("range"), "pyramid": self.ensure_pyramid(scan.workspace.root, rid).get("state"),
                    "planes": {a: {"min": float(v.min()), "max": float(v.max()), "mean": float(v.mean())} for a, v in planes.items()}}
        if p["type"] == "slice":
            rid, vol, meta = self._volume_for(scan, p["params"]["recon"])
            if vol is None:
                return {"recon": None, "note": "no finished Reconstruction yet"}
            ax = {"z": 0, "y": 1, "x": 2}[p["params"]["axis"]]
            idx = vol.shape[ax] // 2 if p["params"]["index"] is None else int(p["params"]["index"])
            img = np.asarray(vol[idx] if ax == 0 else vol[:, idx, :] if ax == 1 else vol[:, :, idx], np.float32)
            q = np.percentile(img, [1, 25, 50, 75, 99])
            return {"recon": rid, "shape": list(vol.shape), "axis": p["params"]["axis"], "index": idx, "plane": {"min": float(img.min()), "max": float(img.max()), "mean": float(img.mean()),
                    "percentiles": dict(zip(["1", "25", "50", "75", "99"], map(float, q)))}, "volume_range": meta.get("range"), "recipe": recons.read_json(os.path.join(recons.recon_dir(scan.workspace.root, rid), "recipe.json"), {}) | {"views": "..."}}
        return {"spec": p["params"].get("spec")}

    # ------------------------------------------------------------------ status
    def status(self) -> dict:
        with self.lock:
            sc = self.scan
            return {"scene": self.scene.state, "version": self.scene.version, "undo_depth": self.scene.undo_depth,
                    "scan": None if sc is None else sc.summary(), "scan_proposed": bool(sc and sc.spec.get("proposed")),
                    "workspace": None if sc is None else sc.workspace.root,
                    "jobs": [{k: v for k, v in j.items() if k != "id"} | {"id": j["id"].split(":")[0], "key": j["id"], "label": self._job_label(j), "cancel": j["kind"] == "centre_sweep"}
                             for j in self.jobs.values() if j["state"] == "running"] + self._recon_job_entries(),
                    "reconstructions": [] if sc is None else [{**{k: r[k] for k in ("id", "kind", "source", "state", "centre", "filter", "rows", "bin", "shape", "error")}, "reprojection": self.reproj_summary(sc.workspace.root, r["id"])}
                                                          for r in recons.list_recons(sc.workspace.root)],
                    "movies": [] if sc is None else movie_mod.list_movies(sc.workspace.root),
                    "warnings": list(self.warnings), "process_rss_gb": rss_gb(), "schema": "see instructions"}

    def reload_sources(self) -> dict:
        """Forget cached Scans and derived data (after files changed on disk)."""
        with self.lock:
            n = len(self._scans) + len(self._cache)
            self._scans.clear(); self._cache.clear()
            return {"cleared": n}
