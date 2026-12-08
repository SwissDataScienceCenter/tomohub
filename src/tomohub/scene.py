"""The Scene: the one serializable state that the user and the agent both edit (adapted from tt_viewer's scene.py).

Every change goes through :meth:`Scene.apply` as an RFC 7396 merge-patch (objects merge, null deletes, arrays replace) validated as a whole
before anything is committed; the last HISTORY_DEPTH versions are kept for undo; the file is saved atomically on every change.
The Scene holds the *view*: which Scan, which panels, the current projection, the Display mode. What the person or agent decided about the
data itself (Selection, Detector mask, Rotation centre) lives in the Workspace's scan.json, not here.
"""
from __future__ import annotations

import copy
import json
import os
import re
import time
from typing import Any, Callable

from .errors import TomoHubError

SCHEMA_VERSION = 1
HISTORY_DEPTH = 20
NEW_PREFIX = "new:"
SceneError = TomoHubError   # one error type for the whole package


def merge_patch(target: Any, patch: Any) -> Any:
    if not isinstance(patch, dict):
        return copy.deepcopy(patch)
    out = copy.deepcopy(target) if isinstance(target, dict) else {}
    for k, v in patch.items():
        if v is None:
            out.pop(k, None)
        else:
            out[k] = merge_patch(out.get(k), v)
    return out


def diff_paths(old: Any, new: Any, prefix: str = "") -> list[str]:
    if isinstance(old, dict) and isinstance(new, dict):
        out: list[str] = []
        for k in sorted(set(old) | set(new)):
            sub = f"{prefix}.{k}" if prefix else str(k)
            if k not in old or k not in new:
                out.append(sub)
            else:
                out.extend(diff_paths(old[k], new[k], sub))
        return out
    return [] if old == new else [prefix]


# ---------------------------------------------------------------- parameter specs: declared once; validation, defaults and the agent's instructions come from them
class Spec:
    def __init__(self, default: Any, check: Callable[[Any], Any], hint: str, doc: str = ""):
        self.default, self.check, self.hint, self.doc = default, check, hint, doc

    def clean(self, value, path):
        try:
            return self.check(value)
        except (TypeError, ValueError) as e:
            raise SceneError("invalid_value", str(e), path, self.hint) from e


def _fail(m):
    raise ValueError(m)


def Choice(options, default=None, doc=""):  # noqa: N802
    def check(v):
        if v not in options:
            _fail(f"{v!r} is not allowed")
        return v
    return Spec(options[0] if default is None else default, check, f"use one of {options}", doc)


def Int(lo=None, hi=None, default=0, doc=""):  # noqa: N802
    def check(v):
        if isinstance(v, bool) or not isinstance(v, int):
            _fail(f"{v!r} is not an integer")
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            _fail(f"{v} is outside [{lo}, {hi}]")
        return v
    return Spec(default, check, f"use an integer in [{lo}, {hi}]", doc)


def Bool(default=False, doc=""):  # noqa: N802
    def check(v):
        if not isinstance(v, bool):
            _fail(f"{v!r} is not true or false")
        return v
    return Spec(default, check, "use true or false", doc)


def Range(default=None, doc=""):  # noqa: N802
    """null = automatic; [lo, hi] = manual colour range; {"percentile": [p_lo, p_hi]} = percentiles of a sample."""
    def check(v):
        if v is None:
            return None
        if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v) and v[0] < v[1]:
            return [float(v[0]), float(v[1])]
        if isinstance(v, dict) and set(v) == {"percentile"} and isinstance(v["percentile"], (list, tuple)) and len(v["percentile"]) == 2 \
                and 0 <= v["percentile"][0] < v["percentile"][1] <= 100:
            return {"percentile": [float(v["percentile"][0]), float(v["percentile"][1])]}
        _fail(f"{v!r} is not a range")
    return Spec(default, check, 'use null (automatic), [low, high] with low < high, or {"percentile": [1, 99]}', doc)


def Num(default=None, lo=None, hi=None, doc=""):  # noqa: N802
    """A number or null (automatic)."""
    def check(v):
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            _fail(f"{v!r} is not a number")
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            _fail(f"{v} is outside [{lo}, {hi}]")
        return float(v) if isinstance(v, float) else v
    return Spec(default, check, f"use a number in [{lo}, {hi}] or null (automatic)", doc)


def Str(default=None, doc=""):  # noqa: N802
    """A string or null."""
    def check(v):
        if v is not None and not isinstance(v, str):
            _fail(f"{v!r} is not a string")
        return v
    return Spec(default, check, "use a string or null", doc)


def Cursor(doc=""):  # noqa: N802
    """The Cursor of a Slice viewer: [z, y, x] voxel indices of the Volume (level 0), or null = the middle."""
    def check(v):
        if v is None:
            return None
        if not (isinstance(v, (list, tuple)) and len(v) == 3 and all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in v)):
            _fail(f"{v!r} is not [z, y, x] indices")
        return [int(i) for i in v]
    return Spec(None, check, "use null (the middle) or [z, y, x] non-negative integers", doc)


def Views(doc=""):  # noqa: N802
    """Zoom and pan of the three planes: null = fit, or {"z": [scale, cx, cy], ...}; scale = screen pixels per voxel, (cx, cy) = the voxel at the plane's centre (horizontal, vertical)."""
    def check(v):
        if v is None:
            return None
        if not isinstance(v, dict) or set(v) - {"z", "y", "x"}:
            _fail("views is an object with keys z, y, x")
        out = {}
        for k, t in v.items():
            if t is None:
                continue
            if not (isinstance(t, (list, tuple)) and len(t) == 3 and all(isinstance(i, (int, float)) and not isinstance(i, bool) for i in t) and t[0] > 0):
                _fail(f"view {k}: {t!r} is not [scale > 0, cx, cy]")
            out[k] = [float(i) for i in t]
        return out or None
    return Spec(None, check, 'use null (fit) or {"z": [scale, cx, cy], "y": [...], "x": [...]}', doc)


def Camera(doc=""):  # noqa: N802
    """The view of a 3D panel: null = the default, or {"azimuth": degrees about the vertical (z) axis, "elevation": degrees above the xy plane (-89..89), "zoom": 1 fits the box,
    "pan": [x, y, z] the point at the middle of the picture, as an offset from the box centre in half box diagonals (absent = the centre)}."""
    def check(v):
        if v is None:
            return None
        if not isinstance(v, dict) or set(v) - {"azimuth", "elevation", "zoom", "pan"}:
            _fail("camera is an object with keys azimuth, elevation, zoom, pan")
        out = {}
        for k, x in v.items():
            if k == "pan":
                if x is None:
                    continue
                if not isinstance(x, (list, tuple)) or len(x) != 3 or not all(isinstance(c, (int, float)) and not isinstance(c, bool) and c == c for c in x):
                    _fail(f"camera.pan: {x!r} is not three numbers [x, y, z]")
                pan = [min(max(float(c), -3.0), 3.0) for c in x]
                if any(pan):
                    out["pan"] = pan
                continue
            if not isinstance(x, (int, float)) or isinstance(x, bool):
                _fail(f"camera.{k}: {x!r} is not a number")
            out[k] = float(x)
        if "elevation" in out:
            out["elevation"] = min(max(out["elevation"], -89.0), 89.0)
        if "zoom" in out and not 0.05 <= out["zoom"] <= 50:
            _fail("camera.zoom must be between 0.05 and 50")
        if "azimuth" in out:
            out["azimuth"] = ((out["azimuth"] + 180.0) % 360.0) - 180.0
        return out or None
    return Spec(None, check, 'use null (default view) or {"azimuth": 35, "elevation": 25, "zoom": 1}', doc)


def Free(default=None, doc=""):  # noqa: N802  # noqa: N802
    return Spec(default, lambda v: copy.deepcopy(v), "any JSON", doc)


COLORMAPS = ["gray", "viridis", "magma", "inferno", "cividis", "coolwarm", "RdBu_r"]
MODES = ["counts", "corrected", "attenuation"]
FLATS = ["mean", "leading", "trailing"]
STAT_KEYS = ["mean", "p50", "p95", "p99", "p999", "max", "max_over_p99"]

RANGE_PANELS = ("projection", "sinogram", "slice", "viewer")      # panels with a colour range; they can share it through a link group
MODE_RANGE_PANELS = ("projection", "sinogram")        # their range is in the units of the Display mode; a slice's is not
DEFAULT_GROUP_PANELS = ("projection", "sinogram")      # these join g0 when created (a slice's values are not comparable with projections)
DEFAULT_RANGE_GROUP = "g0"
# link groups: the link key -> (the parameter that is shared, the panel types that can join). Panels in one group of one kind always hold the same value of that
# parameter: change it in one and the others follow. A Slice viewer joins group "vol" for all three by default, so two viewers of two Reconstructions of the same
# object move, zoom and share a colour range together; a difference viewer keeps its own range.
LINKS = {"range": ("range", RANGE_PANELS), "cursor": ("cursor", ("viewer", "ortho")), "zoom": ("views", ("viewer",)), "camera": ("camera", ("ortho", "volume3d"))}
GLOBAL_CURSOR_GROUP = "global"     # the cursor group that is the Scene's `global.cursor`: its members follow the header's slice sliders and move them
VIEWER_GROUP = "vol"


def default_links(ptype: str, params: dict | None = None) -> dict:
    if ptype in DEFAULT_GROUP_PANELS:
        return {"range": DEFAULT_RANGE_GROUP}
    if ptype == "viewer":
        diff = (params or {}).get("display") == "diff"
        return {"cursor": GLOBAL_CURSOR_GROUP, "zoom": VIEWER_GROUP} | ({} if diff else {"range": VIEWER_GROUP})     # the slices follow the header's global sliders; untick `global` to leave
    if ptype == "ortho":
        return {"camera": "cam", "cursor": GLOBAL_CURSOR_GROUP}
    if ptype == "volume3d":
        return {"camera": "cam"}                     # turn one 3D view and the others turn with it (leave the group to turn one alone)
    return {}


PANEL_SPECS: dict[str, dict[str, Spec]] = {
    "projection": {
        "range": Range(None, "colour range; null = percentiles 1..99.5 of 40 evenly spaced projections, so images stay comparable while scrolling"),
        "colormap": Choice(COLORMAPS, doc="matplotlib colormap"),
        "show_mask": Bool(True, "outline the Detector mask on the image"),
        "show_centre": Bool(True, "draw the committed Rotation centre as a dashed cyan vertical line over the picture"),
        "colorbar": Bool(False, "show a colour bar with the scale above the image"),
    },
    "sinogram": {
        "row": Int(0, None, 0, "detector row, 0..H-1"),
        "range": Range(None, "colour range; null = percentiles 1..99"),
        "colormap": Choice(COLORMAPS),
        "projection_stride": Int(1, 1000, 1, "use every n-th projection (a row costs a read of every projection: stride 10 is 10x cheaper)"),
        "mark_unselected": Bool(True, "mark projections outside the Selection with a red tick"),
    },
    "frame_stats": {
        "keys": Free(["mean", "p99", "max"], f"which statistics to draw; any of {STAT_KEYS}"),
        "log": Bool(False, "logarithmic y axis"),
        "mark_unselected": Bool(True, "mark projections outside the Selection"),
    },
    "centre": {
        "method": Choice(["sweep", "mirror"], doc="sweep = one row reconstructed at many candidate centres, best = sharpest; mirror = opposite-projection registration over a few rows"),
        "row": Num(None, 0, None, "detector row for the sweep; null = the middle row"),
        "from_col": Num(None, 0, None, "first candidate column (sweep); null = automatic: 8 px around the mirror estimate or the committed centre"),
        "to_col": Num(None, 0, None, "last candidate column (sweep)"),
        "step": Num(None, 0.01, None, "candidate spacing in columns (sweep); null = 1"),
        "filter": Choice(["ram-lak", "shepp-logan", "cosine", "hamming", "hann"], doc="reconstruction filter used by the sweep"),
        "pad_factor": Num(2.0, 1.0, 3.0, "sinogram padding (interior-tomography halo fix); 2.0 is the project standard"),
        "metric": Choice(["tv", "tenengrad"], doc="tv = minus the total variation of the smoothed slice (robust, the default); tenengrad = gradient energy (noise-dominated on real data)"),
        "bin": Num(None, 1, 16, "bin the detector columns by this factor for the sweep; null = the finest affordable (<= 2048 columns on a GPU, <= 512 on the CPU reference). Coarse binning biases the peak by up to ~0.5 px: refine at bin 1 or 2"),
        "max_views": Int(16, 20000, 500, "use at most this many of the selected projections (evenly spread)"),
        "n_mosaic": Int(0, 12, 7, "how many reconstructed slices to show next to the score curve"),
        "destripe": Bool(False, "remove per-column bias (rings) from the row's sinogram first, kernel 31. Off by default: on a small or narrow object the view average still contains the object and destriping shifts the centre by up to half a pixel"),
        "rows": Int(1, 15, 5, "mirror method: how many rows to register"),
        "refine": Bool(True, "after the sweep, look at 9 finer candidates around the peak (the final answer is a least-squares parabola through them)"),
    },
    "slice": {
        "recon": Str(None, "which Reconstruction (r1, r2, ...); null = the newest finished one"),
        "axis": Choice(["z", "y", "x"], doc="z = a detector row's slice (the y-x plane, the usual axial image); y and x = the orthogonal planes"),
        "index": Num(None, 0, None, "slice number along the axis; null = the middle"),
        "range": Range(None, "colour range; null = percentiles 1..99.5 of a sample of the volume"),
        "colormap": Choice(COLORMAPS, doc="matplotlib colormap"),
    },
    "reproj": {
        "recon": Str(None, "which Reconstruction (r1, r2, ...); null = the newest one that has a re-projection"),
        "against": Str(None, "a second Reconstruction drawn dashed in the curves, to compare how well each explains the data"),
        "show": Choice(["views", "rows", "columns", "image"], doc="views = residual RMS per projection (red = not used by the Recipe); rows = per detector row; columns = per detector column; image = measured, re-projection and residual of one projection"),
        "view": Num(None, 0, None, "projection shown by `image`; null = the current projection (global.projection)"),
        "range": Range(None, "image: colour range of the measured and re-projected pictures; null = percentiles 1..99.5 of the measured one"),
        "residual_range": Num(None, 1e-6, None, "image: residual colour range is +-this; null = 4 times the residual RMS of that projection"),
        "colormap": Choice(COLORMAPS, doc="matplotlib colormap of the measured and re-projected pictures"),
        "mark_unused": Bool(True, "views: mark projections the Recipe did not use with a red line"),
    },
    "spectrum": {
        "recons": Free(None, 'which Reconstructions, a list like ["r1", "r2"]; null = every finished Reconstruction (at most 6)'),
        "show": Choice(["power", "correlation"], doc="power = the azimuthally averaged power spectrum of the axial slices (log scale; noise is the flat tail, blur the early fall-off); correlation = the Fourier ring correlation of each Reconstruction with `against`, per spatial frequency"),
        "against": Str(None, "correlation: the reference Reconstruction; null = the first one listed"),
        "align": Bool(False, "correlation: first remove the in-plane translation between each Reconstruction and the reference (phase correlation, sub-voxel), so that the curve measures what is left once a rotation-centre shift is taken out"),
        "slices": Int(1, 64, 16, "how many axial slices (evenly spread over the middle 80 % of the rows) are transformed and averaged; each is a 2D FFT at full size"),
        "bins": Int(16, 512, 128, "number of frequency rings between 0 and Nyquist (0.5 cycles per voxel)"),
    },
    "slice_error": {
        "a": Str(None, "first Reconstruction; null = the one of the linked `viewer` if it compares two, else the second newest finished one"),
        "b": Str(None, "second Reconstruction; null = the `against` of the linked viewer, else the newest finished one"),
        "metric": Choice(["rms", "relative", "correlation"], doc="rms = RMS of a - b per axial slice; relative = that divided by the standard deviation of a's slice; correlation = the correlation of the two slices"),
        "viewer": Str(None, "id of a Slice viewer panel (e.g. p17): the dashed line follows its z cursor and a click on the curve moves that cursor (and every viewer linked to it)"),
    },
    "ortho": {
        "viewer": Str(None, "id of a Slice viewer panel (e.g. p17): the three planes are at its Cursor, in its colour range and colormap, and the part of each plane visible in that viewer is outlined in yellow; null = use the parameters below"),
        "recon": Str(None, "which Reconstruction or Fourier volume (r1, f1, ...); null = the newest finished Reconstruction (ignored when `viewer` is set)"),
        "cursor": Cursor("where the three planes meet, [z, y, x] voxel indices; null = the middle (ignored when `viewer` is set)"),
        "range": Range(None, "colour range; null = the Volume's (percentiles 1..99.5 of a sample)"),
        "colormap": Choice(["viewer"] + COLORMAPS, doc="matplotlib colormap; viewer = the colormap of the linked Slice viewer (the default)"),
        "display": Choice(["a", "curtain"], doc="a = the Volume; curtain = the Volume left of a draggable vertical divider (`split`) and `against` right of it, with one camera and one colour range"),
        "against": Str(None, "curtain: the second Reconstruction or Fourier volume, on the same Grid"),
        "split": Num(0.5, 0.0, 1.0, "curtain: where the divider is, as a fraction of the picture's width (drag it in the page)"),
        "camera": Camera("azimuth, elevation (degrees), zoom and pan of the view; in the page drag to turn it, Cmd/Ctrl + drag to move it sideways"),
        "background": Choice(["dark", "light"], doc="background colour"),
        "max_side": Num(None, 32, 1024, "largest side of the planes that are drawn, in voxels (a pyramid level at most this big); null = 512 in the browser, 256 on a machine without a GPU for the server's own pictures, 512 with one"),
    },
    "volume3d": {
        "recon": Str(None, "which Reconstruction or Fourier volume (r1, f1, ...); null = the newest finished Reconstruction"),
        "mode": Choice(["volume", "iso"], doc="volume = volume rendering (colour and opacity from the value); iso = a shaded surface at each of `levels`"),
        "range": Range(None, "value range of the colour map (and of the opacity ramp); null = the Volume's (percentiles 1..99.5 of a sample)"),
        "colormap": Choice(COLORMAPS, doc="matplotlib colormap"),
        "opacity": Num(0.6, 0.0, 1.0, "volume: the opacity of the densest values; iso: the opacity of the surfaces"),
        "threshold": Num(0.3, 0.0, 0.99, "volume: the fraction of `range` below which the volume is transparent"),
        "levels": Free(None, "iso: the values of the surfaces, a list of numbers; null = the middle of `range`"),
        "display": Choice(["a", "curtain"], doc="a = the Volume; curtain = the Volume left of a draggable vertical divider (`split`) and `against` right of it, with one camera and one colour range"),
        "against": Str(None, "curtain: the second Reconstruction or Fourier volume, on the same Grid"),
        "split": Num(0.5, 0.0, 1.0, "curtain: where the divider is, as a fraction of the picture's width (drag it in the page)"),
        "camera": Camera("azimuth, elevation (degrees), zoom and pan of the view; in the page drag to turn it, Cmd/Ctrl + drag to move it sideways"),
        "background": Choice(["dark", "light"], doc="background colour"),
        "max_side": Num(None, 32, 1024, "largest side of the volume that is drawn, in voxels (a pyramid level at most this big); null = 256 in the browser; the server's own pictures (snapshots) use 256 without a GPU and 512 with one"),
    },
    "movie": {
        "movie": Str(None, "which movie (m1, m2, ...) made by run_job movie; null = the newest finished one"),
        "loop": Bool(False, "play again when it ends"),
        "autoplay": Bool(False, "start playing when it appears"),
    },
    "viewer": {
        "visible": Free(None, "set by the page: the part of each plane visible at the current zoom, {z: [left, top, right, bottom], y: ..., x: ...} in level-0 voxels (used by the Ortho view)"),
        "recon": Str(None, "which Reconstruction or Fourier volume (r1, f1, ...); null = the newest finished Reconstruction"),
        "against": Str(None, "a second Reconstruction to compare with; used by display = diff"),
        "display": Choice(["a", "diff", "curtain", "blink", "checker"], doc="a = the Reconstruction; diff = the Reconstruction minus `against`; curtain = the Reconstruction left of a draggable divider (`split`) and `against` right of it; blink = the two alternate every 0.7 s; checker = squares of `cell` pixels alternate. All but `a` need `against` on the same Grid (the same rows, binning and size). diff wants a diverging colormap (coolwarm, RdBu_r) and its own range; the others share the ordinary colour range"),
        "split": Num(0.5, 0.0, 1.0, "curtain: where the divider is, as a fraction of the plane's width (drag it in the page)"),
        "cell": Int(8, 512, 64, "checker: the size of a square in screen pixels"),
        "cursor": Cursor("the crosshair, [z, y, x] voxel indices; the three planes are the slices through it"),
        "views": Views("zoom and pan of each plane (set by the mouse: wheel zooms, drag pans, double-click fits)"),
        "range": Range(None, "colour range shared by the three planes; null = percentiles 1..99.5 of a sample of the volume"),
        "colormap": Choice(COLORMAPS, doc="matplotlib colormap"),
        "colorbar": Bool(False, "show a colour bar with the scale above the planes"),
        "crosshair": Bool(True, "snapshots and movies: draw the Cursor's crosshair (yellow lines) on each plane, so that the position of the other two planes shows; the page always draws it"),
    },
    "plot": {"spec": Free(None, "a plot spec: {type: line|scatter|bar|hist|heatmap, series: [{x, y, z, label}], title, xlabel, ylabel, xscale, yscale}; <= 5000 inline numbers, larger data as {npz, key}")},
}
GLOBAL_SPECS = {
    "projection": Int(0, None, 0, "the current projection index, shared by every projection-type panel"),
    "mode": Choice(MODES, "attenuation", "Display mode of every projection-type panel"),
    "flat": Choice(FLATS, "mean", "which flat frames to use when the mode needs them"),
    "cursor": Cursor("the slice cursor [z, y, x] (level-0 voxels; null = the middle) that every Slice viewer and Ortho view in cursor group 'global' follows: set link.cursor to 'global' on a panel to make it follow, and the header's z, y, x sliders move it"),
}


def defaults_for(spec):
    return {k: (defaults_for(v) if isinstance(v, dict) else copy.deepcopy(v.default)) for k, v in spec.items()}


def clean_params(spec: dict, given: dict, path: str) -> dict:
    out = {}
    for k, v in given.items():
        if k not in spec:
            raise SceneError("unknown_key", f"unknown parameter {k!r}", f"{path}.{k}", f"allowed: {sorted(spec)}")
        out[k] = spec[k].clean(v, f"{path}.{k}")
    for k, s in spec.items():
        out.setdefault(k, copy.deepcopy(s.default))
    return out


def initial_state() -> dict:
    return {"schema": SCHEMA_VERSION, "meta": {"next_panel": 1}, "sources": {"scan": None},
            "global": {k: copy.deepcopy(s.default) for k, s in GLOBAL_SPECS.items()}, "layout": {"columns": 2}, "panels": {}}


def schema_text() -> str:
    """The live parameter schema, rendered for the agent's instructions (so the agent always sees the running version's)."""
    lines = ["Global state (apply -> global): " + "; ".join(f"{k} ({s.doc})" for k, s in GLOBAL_SPECS.items())]
    for t, spec in PANEL_SPECS.items():
        lines.append(f"panel '{t}': " + "; ".join(f"{k}={s.default!r} ({s.doc})" if s.doc else f"{k}={s.default!r}" for k, s in spec.items()))
    return "\n".join(lines)


class Scene:
    """`limits` = {"n_projections": N, "detector_shape": [H, W]} once a Scan is loaded; `limits_for(sources)` lets the app read them from file headers."""

    def __init__(self, path: str | None = None, limits: dict | None = None, limits_for: Callable[[dict], dict] | None = None):
        self.path, self.limits, self.limits_for = path, limits or {}, limits_for
        self.state, self.version, self._history = initial_state(), 0, []
        self.validators: list[Callable[[dict], None]] = []
        self.restore_warning = None
        if path and os.path.exists(path):
            try:
                self.state = self.validate(json.load(open(path)))
            except Exception as e:   # unrestorable: keep a .bak and start empty, with a warning
                os.replace(path, path.replace(".json", "") + ".bak.json")
                self.restore_warning = f"saved scene could not be restored ({e}); moved to .bak.json"

    # ---- validation
    def _validate_global(self, g: dict, limits: dict) -> dict:
        out = {}
        for k, v in g.items():
            if k not in GLOBAL_SPECS:
                raise SceneError("unknown_key", f"unknown global key {k!r}", f"global.{k}", f"allowed: {sorted(GLOBAL_SPECS)}")
            out[k] = GLOBAL_SPECS[k].clean(v, f"global.{k}")
        for k, s in GLOBAL_SPECS.items():
            out.setdefault(k, s.default)
        n = limits.get("n_projections")
        if n == 0:                                      # a Reconstruction-only Workspace: there is no current projection, the index stays 0
            if out["projection"] != 0:
                raise SceneError("out_of_range", f"projection {out['projection']} but this Workspace has no projections", "global.projection", "leave it at 0")
        elif n is not None and not 0 <= out["projection"] < n:
            raise SceneError("out_of_range", f"projection {out['projection']} but the Scan has {n}", "global.projection", f"use 0..{n - 1}")
        return out

    def _validate_panels(self, panels: dict, columns: int, limits: dict) -> dict:
        out, occupied = {}, set()
        for pid, p in panels.items():
            path = f"panels.{pid}"
            if not isinstance(p, dict) or p.get("type") not in PANEL_SPECS:
                raise SceneError("invalid_value", f"panel {pid} needs a type", f"{path}.type", f"use one of {sorted(PANEL_SPECS)}")
            g = p.get("grid") or {}
            if not all(isinstance(g.get(k), int) and not isinstance(g.get(k), bool) for k in ("row", "col", "w", "h")):
                raise SceneError("invalid_value", "grid needs integer row, col, w, h", f"{path}.grid", "e.g. {row: 0, col: 0, w: 1, h: 1}")
            if g["row"] < 0 or g["col"] < 0 or g["w"] < 1 or g["h"] < 1 or g["col"] + g["w"] > columns:
                raise SceneError("grid_out_of_bounds", f"panel {pid} does not fit in {columns} columns", f"{path}.grid", f"columns 0..{columns - 1}")
            cells = {(g["row"] + r, g["col"] + c) for r in range(g["h"]) for c in range(g["w"])}
            if cells & occupied:
                raise SceneError("grid_overlap", f"panel {pid} overlaps another panel", f"{path}.grid", "move it to a free cell")
            occupied |= cells
            params = clean_params(PANEL_SPECS[p["type"]], p.get("params") or {}, f"{path}.params")
            h = (limits.get("detector_shape") or [None])[0]
            if p["type"] == "sinogram" and h is not None and not 0 <= params["row"] < h:
                raise SceneError("out_of_range", f"row {params['row']} but the detector has {h} rows", f"{path}.params.row", f"use 0..{h - 1}")
            if p["type"] == "frame_stats":
                bad = [k for k in params["keys"] if k not in STAT_KEYS] if isinstance(params["keys"], list) else ["keys"]
                if bad:
                    raise SceneError("invalid_value", f"unknown statistics {bad}", f"{path}.params.keys", f"use a list from {STAT_KEYS}")
            link = p.get("link") or {}
            if not isinstance(link, dict) or set(link) - set(LINKS):
                raise SceneError("invalid_value", f"link takes only {sorted(LINKS)}", f"{path}.link", 'e.g. {"range": "g0", "cursor": "vol"} (null leaves a group)')
            clean_link = {}
            for key, gid in link.items():
                if gid is None:
                    continue
                if p["type"] not in LINKS[key][1] or not isinstance(gid, str) or not re.fullmatch(r"[A-Za-z0-9_]{1,16}", gid):
                    raise SceneError("invalid_value", f"{gid!r} is not a {key} group for a {p['type']} panel", f"{path}.link.{key}",
                                     f"a name like g0 (letters, digits, _); {key} links are for {list(LINKS[key][1])}")
                clean_link[key] = gid
            label = p.get("label")
            if label is not None and (not isinstance(label, str) or len(label) > 80):
                raise SceneError("invalid_value", "label must be a string of at most 80 characters", f"{path}.label", 'e.g. "r1: centre 1009.2" (null clears it)')
            out[pid] = {"type": p["type"], "grid": {k: g[k] for k in ("row", "col", "w", "h")}, "params": params, "link": clean_link} | ({"label": label} if label else {})
        return out

    def validate(self, state: dict) -> dict:
        if not isinstance(state, dict):
            raise SceneError("invalid_patch", "the patched scene is not an object")
        extra = set(state) - {"schema", "meta", "sources", "global", "layout", "panels"}
        if extra:
            raise SceneError("unknown_key", f"unknown top-level key(s) {sorted(extra)}", sorted(extra)[0], "allowed: sources, global, layout, panels")
        cols = state.get("layout", {}).get("columns")
        if isinstance(cols, bool) or not isinstance(cols, int) or not 1 <= cols <= 6:
            raise SceneError("invalid_value", "layout.columns must be an integer in 1..6", "layout.columns", "use 1 to 6")
        scan = (state.get("sources") or {}).get("scan")
        if scan is not None and (not isinstance(scan, dict) or not isinstance(scan.get("workspace"), str) or not scan["workspace"]):
            raise SceneError("invalid_value", "sources.scan needs a workspace name", "sources.scan.workspace", 'e.g. {"workspace": "file_4"}')
        src = {"scan": None if scan is None else {"workspace": scan["workspace"]}}
        limits = self.limits_for(src) if self.limits_for else self.limits
        clean = {"schema": SCHEMA_VERSION, "meta": dict(state.get("meta", {"next_panel": 1})), "sources": src,
                 "global": self._validate_global(state.get("global", {}), limits), "layout": {"columns": cols},
                 "panels": self._validate_panels(state.get("panels", {}), cols, limits)}
        for check in self.validators:
            check(clean)
        return clean

    # ---- changes
    def _free_cell(self, panels, columns):
        taken = {(p["grid"]["row"] + r, p["grid"]["col"] + c) for p in panels.values() for r in range(p["grid"]["h"]) for c in range(p["grid"]["w"])}
        row = 0
        while True:
            for col in range(columns):
                if (row, col) not in taken:
                    return {"row": row, "col": col, "w": 1, "h": 1}
            row += 1

    def plan(self, patch: dict):
        if not isinstance(patch, dict):
            raise SceneError("invalid_patch", "the patch must be a JSON object")
        patch, new_ids, base = copy.deepcopy(patch), {}, copy.deepcopy(self.state)
        pp = patch.get("panels")
        if isinstance(pp, dict):
            for key in [k for k in pp if k.startswith(NEW_PREFIX)]:
                spec = pp.pop(key)
                if not isinstance(spec, dict) or "type" not in spec:
                    raise SceneError("invalid_value", "a new panel needs a type", f"panels.{key}.type", f"use one of {sorted(PANEL_SPECS)}")
                n = base["meta"]["next_panel"]
                base["meta"]["next_panel"] = n + 1
                pid, new_ids[key] = f"p{n}", f"p{n}"
                cols = patch.get("layout", {}).get("columns", base["layout"]["columns"])
                base["panels"][pid] = {"type": spec["type"], "grid": spec.get("grid") or self._free_cell(base["panels"], cols), "params": spec.get("params", {}),
                                       "link": spec["link"] if "link" in spec else default_links(spec["type"], spec.get("params")),
                                       **({"label": spec["label"]} if "label" in spec else {})}
            for pid, spec in list(pp.items()):    # a type change resets the params to the new type's defaults
                if isinstance(spec, dict) and pid in base["panels"] and "type" in spec and spec["type"] != base["panels"][pid]["type"]:
                    base["panels"][pid]["params"] = {}
        merged = merge_patch(base, patch)
        self._sync_ranges(self.state, base, merged, patch, new_ids)
        return self.validate(merged), new_ids

    def _sync_ranges(self, old: dict, base: dict, merged: dict, patch: dict, new_ids: dict) -> None:
        """Panels in one link group share the linked parameter (see LINKS): changing it in any member changes it for all (the last member the patch names wins);
        a panel that joins a group takes the group's value. Changing the Display mode or flat also resets every projection/sinogram colour range to automatic
        (a manual range is in the units of the mode it was set in) unless the same patch names a range."""
        pp = patch.get("panels") if isinstance(patch.get("panels"), dict) else {}
        named = lambda pid, prm: (isinstance(pp.get(pid), dict) and isinstance(pp[pid].get("params"), dict) and prm in pp[pid]["params"]) \
            or (pid in new_ids.values() and prm in (base["panels"][pid].get("params") or {}))
        allp = {pid: p for pid, p in merged.get("panels", {}).items() if isinstance(p, dict)}
        g_old, g_new = old.get("global", {}), merged.get("global", {})
        if (g_old.get("mode"), g_old.get("flat")) != (g_new.get("mode"), g_new.get("flat")):
            for pid, p in allp.items():
                if p.get("type") in MODE_RANGE_PANELS and not named(pid, "range"):
                    p.setdefault("params", {})["range"] = None
        # the global slice cursor: panels in cursor group "global" mirror global.cursor; moving one of them (or the header's sliders) moves them all
        members = [pid for pid, p in allp.items() if p.get("type") in LINKS["cursor"][1] and (p.get("link") or {}).get("cursor") == GLOBAL_CURSOR_GROUP]
        gnamed = isinstance(patch.get("global"), dict) and "cursor" in patch["global"]
        if members or gnamed:
            touched = [m for m in members if named(m, "cursor")]
            if gnamed:
                value = g_new.get("cursor")
            elif touched:
                value = allp[touched[-1]].get("params", {}).get("cursor")
            else:
                value = g_new.get("cursor")
                if value is None:                       # nothing is global yet: the first panel that joined lends its cursor
                    value = next((allp[m]["params"].get("cursor") for m in members if allp[m].get("params", {}).get("cursor") is not None), None)
            merged.setdefault("global", {})["cursor"] = copy.deepcopy(value)
            for m in members:
                allp[m].setdefault("params", {})["cursor"] = copy.deepcopy(value)
        for key, (prm, types) in LINKS.items():
            groups: dict = {}
            for pid, p in allp.items():
                gid = (p.get("link") or {}).get(key)
                if key == "cursor" and gid == GLOBAL_CURSOR_GROUP:
                    continue
                if p.get("type") in types and isinstance(gid, str):
                    groups.setdefault(gid, []).append(pid)
            for gid, members in groups.items():
                touched = [m for m in members if named(m, prm)]
                if touched:
                    value = allp[touched[-1]].get("params", {}).get(prm)
                else:
                    stayed = [m for m in members if (old.get("panels", {}).get(m, {}).get("link") or {}).get(key) == gid]
                    if not stayed or len(stayed) == len(members):
                        continue
                    value = copy.deepcopy(old["panels"][stayed[0]]["params"].get(prm))
                for m in members:
                    allp[m].setdefault("params", {})[prm] = copy.deepcopy(value)

    def apply(self, patch: dict, author: str = "agent", note: str = "") -> dict:
        new_state, new_ids = self.plan(patch)
        changed = diff_paths(self.state, new_state)
        if changed:
            self._history.append({"version": self.version, "author": author, "note": note, "time": time.time(), "state": copy.deepcopy(self.state)})
            del self._history[:-HISTORY_DEPTH]
            self.state, self.version = new_state, self.version + 1
            self.save()
        return {"changed": changed, "new_panels": new_ids}

    def undo(self, steps: int = 1) -> int:
        done = 0
        while done < steps and self._history:
            self.state = self._history.pop()["state"]
            self.version += 1
            done += 1
        if done:
            self.save()
        return done

    def history(self) -> list[dict]:
        return [{k: h[k] for k in ("version", "author", "note", "time")} for h in self._history]

    @property
    def undo_depth(self) -> int:
        return len(self._history)

    def save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.state, f, indent=1)
        os.replace(tmp, self.path)   # atomic
