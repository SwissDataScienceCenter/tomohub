"""Movies (M6): a panel (or several side by side) rendered once per frame while one thing sweeps, written as H.264 (or an animated GIF without ffmpeg).

    sweep {"kind": "projections", "from": 0, "to": 1000, "step": 1}          the current projection (global.projection): projection, sinogram and statistics panels, re-projection images
    sweep {"kind": "slices", "axis": "z", "from": 0, "to": 255, "step": 1}    the Cursor along one axis of every Slice viewer / Ortho view among the panels
    sweep {"kind": "turntable", "azimuth": [0, 360], "elevation": 25, "frames": 120}   the camera of every Ortho view / Volume panel among the panels

A movie is a *job*: `python -m tomohub.movie <dir>` renders in its own process from a private copy of the Scene (the person's Scene is never touched), reads `request.json`,
writes `movie.mp4` (or `movie.gif`), `poster.png` (the first frame) and `status.json`, and honours a `cancel` file. The frames are drawn by the same server renderer as a
`snapshot` (the 3D panels by the VTK worker), so what a movie shows is what a snapshot of each frame shows.
Layout on disk, in the Workspace: movies/<id>/{request.json, scene.json, status.json, worker.log, movie.mp4|gif, poster.png, cancel}; ids m1, m2, ... never reused."""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback

from .errors import TomoHubError
from .recons import read_json, write_json

SWEEPS = ("projections", "slices", "turntable")
MAX_FRAMES = 4000
DEFAULT_SIZE = (640, 480)
FFMPEG_CANDIDATES = ("/myhome/tools/ffmpeg/bin/ffmpeg",)        # the persistent copy (not in the RunAI image); `which ffmpeg` and imageio-ffmpeg come after


def movies_root(ws_root: str) -> str:
    return os.path.join(ws_root, "movies")


def movie_dir(ws_root: str, mid: str) -> str:
    return os.path.join(movies_root(ws_root), mid)


def new_id(ws_root: str) -> str:
    os.makedirs(movies_root(ws_root), exist_ok=True)
    n = max([int(m.group(1)) for d in os.listdir(movies_root(ws_root)) if (m := re.fullmatch(r"m(\d+)", d))] or [0])
    mid = f"m{n + 1}"
    os.makedirs(movie_dir(ws_root, mid))
    return mid


def read_status(mdir: str) -> dict:
    return read_json(os.path.join(mdir, "status.json"), {"state": "unknown"})


def output_path(mdir: str):
    for ext in ("mp4", "gif"):
        p = os.path.join(mdir, f"movie.{ext}")
        if os.path.exists(p):
            return p
    return None


def list_movies(ws_root: str) -> list[dict]:
    out = []
    root = movies_root(ws_root)
    for d in sorted(os.listdir(root), key=lambda s: int(s[1:]) if s[1:].isdigit() else 0) if os.path.isdir(root) else []:
        req, st = read_json(os.path.join(root, d, "request.json")), read_status(os.path.join(root, d))
        if req is None:
            continue
        out.append({"id": d, "state": st.get("state"), "frames": req["n_frames"], "done": st.get("done", 0), "panels": req["panels"], "sweep": req["sweep"]["kind"], "fps": req["fps"],
                    "format": st.get("format") or req["format"], "seconds": st.get("seconds"), "error": st.get("error"), "created": st.get("created")})
    return out


def find_ffmpeg():
    """The ffmpeg to use: $TOMOHUB_FFMPEG, the persistent copy, PATH, the imageio-ffmpeg wheel; None = an animated GIF is written instead."""
    for c in (os.environ.get("TOMOHUB_FFMPEG"), *FFMPEG_CANDIDATES, shutil.which("ffmpeg")):
        if c and os.path.exists(c):
            return c
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _frange(a, b, step):
    n = int((b - a) // step) + 1
    return [a + k * step for k in range(max(n, 0))]


def plan(sweep: dict, panels: dict, scan_n: int, vol_shapes: dict) -> list[dict]:
    """The Scene patch of every frame. `panels` = {pid: panel dict} (the panels in the movie), `vol_shapes` = {pid: level-0 shape of the volume it shows}."""
    kind = sweep.get("kind")
    if kind not in SWEEPS:
        raise TomoHubError("bad_sweep", f"unknown sweep kind {kind!r}", "sweep.kind", f"use one of {SWEEPS}")
    extra = set(sweep) - {"kind", "from", "to", "step", "axis", "azimuth", "elevation", "frames", "zoom", "pan"}
    if extra:
        raise TomoHubError("unknown_parameter", f"unknown sweep keys {sorted(extra)}", "sweep", "see run_job's docstring for the keys of each sweep kind")
    if kind == "projections":
        a, b, step = int(sweep.get("from", 0)), int(sweep.get("to", scan_n - 1)), int(sweep.get("step", 1))
        if not (0 <= a <= b < scan_n) or step < 1:
            raise TomoHubError("bad_sweep", f"projections {a}..{b} step {step} outside 0..{scan_n - 1}", "sweep", f"use 0 <= from <= to <= {scan_n - 1}, step >= 1")
        if not any(p["type"] in ("projection", "sinogram", "frame_stats", "reproj") for p in panels.values()):
            raise TomoHubError("bad_sweep", "no panel in the movie follows the current projection", "panels", "use a projection, sinogram, frame_stats or reproj panel")
        return [{"global": {"projection": i}} for i in range(a, b + 1, step)]
    if kind == "slices":
        ax = {"z": 0, "y": 1, "x": 2}.get(sweep.get("axis"))
        if ax is None:
            raise TomoHubError("bad_sweep", "slices needs axis z, y or x", "sweep.axis", 'e.g. {"kind": "slices", "axis": "z"}')
        targets = [pid for pid, p in panels.items() if p["type"] in ("viewer", "ortho")]
        if not targets:
            raise TomoHubError("bad_sweep", "no Slice viewer or Ortho view among the panels", "panels", "a slices sweep moves the Cursor of a viewer or ortho panel")
        n = min(vol_shapes[t][ax] for t in targets)
        a, b, step = int(sweep.get("from", 0)), int(sweep.get("to", n - 1)), int(sweep.get("step", 1))
        if not (0 <= a <= b < n) or step < 1:
            raise TomoHubError("bad_sweep", f"slices {a}..{b} step {step} outside 0..{n - 1}", "sweep", f"axis {sweep['axis']} has {n} slices")
        frames = []
        for i in range(a, b + 1, step):
            patch = {}
            for t in targets:
                cur = list(panels[t]["params"].get("cursor") or [s // 2 for s in vol_shapes[t]])
                cur[ax] = i
                patch[t] = {"params": {"cursor": cur}}
            frames.append({"panels": patch})
        return frames
    # turntable
    targets = [pid for pid, p in panels.items() if p["type"] in ("ortho", "volume3d")]
    if not targets:
        raise TomoHubError("bad_sweep", "no Ortho view or Volume panel among the panels", "panels", "a turntable turns the camera of a 3D panel")
    a0, a1 = (sweep.get("azimuth") or [0, 360])[:2]
    n = int(sweep.get("frames", 120))
    if n < 2:
        raise TomoHubError("bad_sweep", "frames must be at least 2", "sweep.frames", "e.g. 120")
    frames = []
    for k in range(n):
        az = a0 + (a1 - a0) * k / n                                # the last frame is not the first again: the movie loops
        cam = {"azimuth": ((az + 180.0) % 360.0) - 180.0, "elevation": float(sweep.get("elevation", 25)), "zoom": float(sweep.get("zoom", 1.0)), "pan": sweep.get("pan")}      # a turntable is centred unless the sweep says otherwise (null removes a panel's pan)
        frames.append({"panels": {t: {"params": {"camera": cam}} for t in targets}})
    return frames


# ---------------------------------------------------------------------------------------------------------------- the worker
def _compose(images, cells):
    """The panels side by side, each in its own cell (width, height) fixed by the first frame, on white; a later frame whose picture has another size is resized to its cell."""
    from PIL import Image
    ims = [im.convert("RGB") if im.size == c else im.convert("RGB").resize(c) for im, c in zip(images, cells)]
    w, h = sum(c[0] for c in cells), max(c[1] for c in cells)
    out = Image.new("RGB", (w + w % 2, h + h % 2), (255, 255, 255))                   # even sides for yuv420p
    x = 0
    for im, c in zip(ims, cells):
        out.paste(im, (x, 0))
        x += c[0]
    return out


def run(mdir: str) -> int:
    from PIL import Image
    from .hub import Hub
    req = read_json(os.path.join(mdir, "request.json"))
    spath, cancel = os.path.join(mdir, "status.json"), os.path.join(mdir, "cancel")
    st = read_json(spath, {})
    st.update(state="running", pid=os.getpid(), error=None, done=0)
    st.setdefault("created", time.time())
    write_json(spath, st)
    t0 = time.time()
    proc = None
    try:
        hub = Hub(workspace_root=req["workspace_root"], scene_path=os.path.join(mdir, "scene.json"), read_roots=["/"])
        from . import render
        render.RESAMPLE = req.get("downsample", "nearest")
        panels, frames, fps = req["panels"], req["patches"], req["fps"]
        sizes = req.get("sizes") or {pid: req["size"] for pid in panels}
        ffmpeg = find_ffmpeg() if req["format"] == "mp4" else None
        fmt = "mp4" if ffmpeg else "gif"
        gif_frames, size, cells = [], None, None
        for k, patch in enumerate(frames):
            if os.path.exists(cancel):
                st.update(state="cancelled", seconds=time.time() - t0)
                write_json(spath, st)
                if proc is not None:
                    proc.stdin.close()
                    proc.kill()
                return 0
            hub.apply(patch, "movie", f"frame {k}")
            ims = [Image.open(io.BytesIO(hub.render_panel(pid, sizes[pid][0], sizes[pid][1], True).png)) for pid in panels]
            if size is None:                                         # the first frame fixes the cells (a Slice viewer's height depends on its plane) and the frame size, even for yuv420p
                cells = [i.size for i in ims]
                size = (sum(c[0] for c in cells), max(c[1] for c in cells))
                if max(size) > 8192:
                    raise RuntimeError(f"frames of {size[0]} x {size[1]} pixels are too big (limit 8192): use a smaller size or fewer panels")
            im = _compose(ims, cells)
            if k == 0:
                im.save(os.path.join(mdir, "poster.png"))
                if fmt == "mp4":
                    proc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{im.size[0]}x{im.size[1]}", "-r", str(fps), "-i", "-",
                                             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "veryfast", "-movflags", "+faststart", os.path.join(mdir, "movie.mp4")],
                                            stdin=subprocess.PIPE, stderr=open(os.path.join(mdir, "ffmpeg.log"), "w"))
            if fmt == "mp4":
                proc.stdin.write(im.tobytes())
            else:
                gif_frames.append(im.convert("P", palette=Image.ADAPTIVE))
            if k % 5 == 0 or k == len(frames) - 1:
                st.update(done=k + 1, seconds=time.time() - t0, format=fmt)
                write_json(spath, st)
        if fmt == "mp4":
            proc.stdin.close()
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg exited with code {rc}: {open(os.path.join(mdir, 'ffmpeg.log')).read()[-300:]}")
        else:
            gif_frames[0].save(os.path.join(mdir, "movie.gif"), save_all=True, append_images=gif_frames[1:], duration=int(1000 / fps), loop=0)
        st.update(state="done", done=len(frames), seconds=time.time() - t0, finished=time.time(), format=fmt)
        write_json(spath, st)
        return 0
    except Exception as e:
        if proc is not None:
            try:
                proc.kill()
            except OSError:
                pass
        st.update(state="failed", error=f"{type(e).__name__}: {str(e)[:300]}", seconds=time.time() - t0)
        write_json(spath, st)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(run(sys.argv[1]))
