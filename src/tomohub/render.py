"""Server-side rendering of panels to PNG (matplotlib, Agg, no pyplot, so it is safe from any thread). Used for Snapshots and for the
non-canvas panels. Each render returns the PNG plus where its named axes ended up, so a click (fractions of the image) maps back to data."""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .errors import TomoHubError

DPI = 100
RESAMPLE = "nearest"      # how an image with more pixels than the axes it is drawn in is reduced: "nearest" = one source pixel per screen pixel (matplotlib's own, the noise is kept), "average" = the mean of the source pixels that fall in each screen pixel (area averaging, the noise is reduced). Set by the movie worker.
MAX_INLINE_NUMBERS = 5000
MAX_POINTS = 500_000


@dataclass
class Rendered:
    png: bytes
    size: tuple
    axes: dict = field(default_factory=dict)   # name -> {"bbox": (x0, y0, x1, y1) in figure fractions, y up; "xlim": ..., "ylim": ...}
    range: tuple | None = None                 # (lo, hi) the picture was drawn with, for the browser's min/max fields
    info: dict = field(default_factory=dict)   # extra facts for the browser (a slice picture: its axis length and index, for the panel's slider)

    def to_data(self, fx: float, fy: float, name: str):
        """(x, y) in data coordinates of a click at fractions (fx right, fy down) of the image, or None outside the axes."""
        a = self.axes.get(name)
        if not a:
            return None
        x0, y0, x1, y1 = a["bbox"]
        fy = 1.0 - fy
        if not (x0 <= fx <= x1 and y0 <= fy <= y1):
            return None
        tx, ty = (fx - x0) / (x1 - x0), (fy - y0) / (y1 - y0)
        (xa, xb), (ya, yb) = a["xlim"], a["ylim"]
        return xa + tx * (xb - xa), ya + ty * (yb - ya)


def fit(img: np.ndarray, aw: float, ah: float) -> np.ndarray:
    """`img` ready to be drawn in axes of about aw x ah screen pixels: with RESAMPLE == "average" an image bigger than that is reduced by area averaging (PIL's BOX filter on float32);
    otherwise it is returned unchanged and matplotlib picks one source pixel per screen pixel."""
    if RESAMPLE != "average":
        return img
    h, w = img.shape
    tw, th = max(int(round(aw)), 1), max(int(round(ah)), 1)
    if tw >= w and th >= h:
        return img
    from PIL import Image
    return np.asarray(Image.fromarray(np.ascontiguousarray(img, np.float32)).resize((min(tw, w), min(th, h)), Image.BOX))


def new_figure(size):
    w, h = size
    return Figure(figsize=(w / DPI, h / DPI), dpi=DPI, facecolor="white")


def finish(fig) -> Rendered:
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    axes = {}
    for ax in fig.axes:
        name = getattr(ax, "_th_name", None)
        if name:
            b = ax.get_position()
            axes[name] = {"bbox": (b.x0, b.y0, b.x1, b.y1), "xlim": tuple(ax.get_xlim()), "ylim": tuple(ax.get_ylim())}
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI)
    w, h = fig.get_size_inches() * DPI
    return Rendered(buf.getvalue(), (int(round(w)), int(round(h))), axes)


def message(size, text) -> Rendered:
    fig = new_figure(size)
    fig.text(0.5, 0.5, text, ha="center", va="center", fontsize=11, color="#555", wrap=True)
    return finish(fig)


def draw_image(img, size, title, lo, hi, cmap="gray", mask=None, flag=None) -> Rendered:
    """A Projection: image + colour bar; `mask` (bool) is outlined in red; `flag` = (text, colour) is written in the corner (e.g. EXCLUDED)."""
    fig = new_figure(size)
    ax = fig.add_axes((0.01, 0.02, 0.84, 0.88))
    ax._th_name = "image"
    im = ax.imshow(fit(img, size[0] * 0.84, size[1] * 0.88), cmap=cmap, vmin=lo, vmax=hi, aspect="equal", interpolation="nearest", extent=(-0.5, img.shape[1] - 0.5, img.shape[0] - 0.5, -0.5))
    if mask is not None and mask.any():
        ax.contour(mask.astype(float), levels=[0.5], colors="red", linewidths=0.8)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=9, loc="left")
    if flag:
        ax.text(0.01, 0.97, flag[0], transform=ax.transAxes, color=flag[1], fontsize=11, fontweight="bold", va="top")
    cax = fig.add_axes((0.87, 0.02, 0.025, 0.88))
    fig.colorbar(im, cax=cax)
    cax.tick_params(labelsize=7)
    return finish(fig)


def draw_slice(img, width, title, lo, hi, cmap="gray", marks=None) -> Rendered:
    """A slice of a Volume. The picture is exactly as tall as the image needs at this width (a y or x plane of a thin volume is a thin strip), so the panel
    around it is as tall as the picture: fixed pixel margins (title above, colour bar to the right), not fractions of a fixed figure."""
    rows, cols = img.shape
    left, right, top, bottom, bar = 6, 78, 24, 6, 14
    aw = max(width - left - right, 50)
    ah = aw * rows / cols
    h = int(round(ah + top + bottom))
    fig = new_figure((width, h))
    ax = fig.add_axes((left / width, bottom / h, aw / width, ah / h))
    ax._th_name = "image"
    im = ax.imshow(fit(img, aw, ah), cmap=cmap, vmin=lo, vmax=hi, aspect="equal", interpolation="nearest", extent=(-0.5, cols - 0.5, rows - 0.5, -0.5))
    if marks:                                                      # the Cursor's crosshair in image pixels: (row, column); the limits stay those of the image
        ax.axhline(marks[0], color="#ffeb3b", lw=0.8, alpha=0.9)
        ax.axvline(marks[1], color="#ffeb3b", lw=0.8, alpha=0.9)
        ax.set_xlim(-0.5, cols - 0.5); ax.set_ylim(rows - 0.5, -0.5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=9, loc="left", pad=4)
    cax = fig.add_axes(((left + aw + 10) / width, bottom / h, bar / width, ah / h))
    fig.colorbar(im, cax=cax)
    cax.tick_params(labelsize=7)
    return finish(fig)


def stack(parts, gap: int = 6) -> Rendered:
    """Several pictures of the same width, one above the other (a Snapshot of the Slice viewer's three planes)."""
    import io as _io

    from PIL import Image
    ims = [Image.open(_io.BytesIO(p.png)).convert("RGB") for p in parts]
    w = max(i.width for i in ims)
    h = sum(i.height for i in ims) + gap * (len(ims) - 1)
    out = Image.new("RGB", (w, h), "white")
    y = 0
    for i in ims:
        out.paste(i, (0, y)); y += i.height + gap
    buf = _io.BytesIO()
    out.save(buf, format="PNG")
    return Rendered(buf.getvalue(), (w, h), {}, parts[0].range, {})


def draw_sinogram(sino, size, title, lo, hi, cmap, index_of_row, current, unselected, angles=None) -> Rendered:
    """Sinogram: x = detector column, y = projection index (top = first). Red ticks mark unselected projections; a line marks the current one."""
    fig = new_figure(size)
    ax = fig.add_axes((0.09, 0.10, 0.76, 0.80))
    ax._th_name = "sino"
    n = len(index_of_row)
    ax.imshow(fit(sino, size[0] * 0.76, size[1] * 0.80), cmap=cmap, vmin=lo, vmax=hi, aspect="auto", interpolation="nearest", extent=(0, sino.shape[1], index_of_row[-1] + 0.5, index_of_row[0] - 0.5))
    for i in unselected:
        ax.plot([0, sino.shape[1] * 0.012], [i, i], color="red", lw=1.5)
    if current is not None:
        ax.axhline(current, color="yellow", lw=0.8)
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_xlabel("detector column", fontsize=8); ax.set_ylabel("projection", fontsize=8)
    ax.tick_params(labelsize=7)
    return finish(fig)


STAT_COLORS = {"mean": "#1f77b4", "p50": "#7f7f7f", "p95": "#2ca02c", "p99": "#ff7f0e", "p999": "#9467bd", "max": "#d62728", "max_over_p99": "#8c564b"}


def draw_frame_stats(fs, keys, log, size, title, current, unselected) -> Rendered:
    fig = new_figure(size)
    ax = fig.add_axes((0.11, 0.14, 0.86, 0.74))
    ax._th_name = "stats"
    x = fs["index"]
    for k in keys:
        ax.plot(x, fs[k], label=k, lw=1.0, color=STAT_COLORS.get(k))
    if log:
        ax.set_yscale("log")
    for i in unselected:
        ax.axvline(i, color="red", alpha=0.35, lw=1)
    if current is not None:
        ax.axvline(current, color="black", lw=0.8, ls="--")
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_xlabel("projection", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, ncol=len(keys), loc="upper right")
    return finish(fig)


def draw_centre_sweep(res, size, title, committed=None, mirror_estimate=None) -> Rendered:
    """Score curve over the candidate centres (best marked) above a mosaic of the slices reconstructed at some of them."""
    fig = new_figure(size)
    mos, idx = res["mosaic"], res["mosaic_index"]
    ax = fig.add_axes((0.10, 0.60 if len(mos) else 0.12, 0.86, 0.28 if len(mos) else 0.76))
    ax._th_name = "curve"
    x, y = res["centres"], res["scores"]
    ax.plot(x, y, "o-", ms=3, lw=1, color="#1f77b4")
    if len(res.get("fine_centres", [])):
        ax.plot(res["fine_centres"], res["fine_scores"], ".", ms=3, color="#9467bd", label="finer")
    ax.axvline(res["best"], color="#2ca02c", lw=1.2, label=f"best {res['best']:.2f}")
    if committed is not None:
        ax.axvline(committed, color="black", ls="--", lw=0.9, label=f"committed {committed:.2f}")
    if mirror_estimate is not None:
        ax.axvline(mirror_estimate, color="#ff7f0e", ls=":", lw=1.2, label=f"mirror {mirror_estimate:.2f}")
    ax.set_xlabel("rotation centre (detector column)", fontsize=8); ax.set_ylabel("score (higher = sharper)", fontsize=8)
    ax.tick_params(labelsize=7); ax.legend(fontsize=7, loc="lower center", ncol=3)
    ax.set_title(title + ("   WARNING: best candidate is at the edge of the range" if res.get("at_edge") else ""), fontsize=9, loc="left",
                 color="#b00020" if res.get("at_edge") else "black")
    if len(mos):
        n = len(mos)
        cols = min(n, 4); rows = int(np.ceil(n / cols))
        lo, hi = np.percentile(mos, (1, 99.5))
        for k in range(n):
            r, c = divmod(k, cols)
            a = fig.add_axes((0.02 + c * 0.96 / cols, 0.02 + (rows - 1 - r) * 0.50 / rows, 0.96 / cols - 0.01, 0.50 / rows - 0.03))
            a.imshow(mos[k], cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
            a.set_xticks([]); a.set_yticks([])
            cand = res["centres"][idx[k]]
            a.set_title(f"{cand:.2f}", fontsize=7, color="#2ca02c" if abs(cand - res["best_candidate"]) < 1e-9 else "black", pad=2)
    return finish(fig)


def draw_centre_mirror(res, size, title, committed=None) -> Rendered:
    """Per-row opposite-projection estimates against the row, with the straight-line fit (the axis tilt) and the median."""
    fig = new_figure(size)
    ax = fig.add_axes((0.12, 0.14, 0.84, 0.72))
    ax._th_name = "mirror"
    rows = [p["row"] for p in res["per_row"]]; cs = [p["centre"] for p in res["per_row"]]
    ax.plot(cs, rows, "o", color="#1f77b4")
    ax.axvline(res["centre"], color="#2ca02c", lw=1.2, label=f"median {res['centre']:.2f}")
    if "fit" in res:
        r = np.array([min(rows), max(rows)]); ax.plot(res["fit"]["slope_px_per_row"] * r + res["fit"]["intercept"], r, "-", color="#d62728", lw=0.9,
                                                          label=f"fit: tilt {res['tilt_deg']:.3f} deg")
    if committed is not None:
        ax.axvline(committed, color="black", ls="--", lw=0.9, label=f"committed {committed:.2f}")
    ax.invert_yaxis()
    ax.set_xlabel("rotation centre (detector column)", fontsize=8); ax.set_ylabel("detector row", fontsize=8)
    ax.tick_params(labelsize=7); ax.legend(fontsize=7)
    ax.set_title(f"{title}   {res['n_pairs']} opposite pair(s), spread {res['spread_px']:.2f} px" + ("   (one pair only)" if res["n_pairs"] == 1 else ""), fontsize=9, loc="left")
    return finish(fig)


# ---------------------------------------------------------------- plot panel (data handed over by the person or agent)
PLOT_TYPES = ("line", "scatter", "bar", "hist", "heatmap")


def _count(v) -> int:
    return 0 if v is None or isinstance(v, dict) else int(np.size(np.asarray(v, dtype=float)))


def check_plot_spec(spec, guard, path="plot.spec"):
    if spec is None:
        return
    if not isinstance(spec, dict) or spec.get("type") not in PLOT_TYPES:
        raise TomoHubError("invalid_value", "a plot spec needs a type", f"{path}.type", f"use one of {list(PLOT_TYPES)}")
    series = spec.get("series")
    if not isinstance(series, list) or not series:
        raise TomoHubError("invalid_value", "a plot spec needs a non-empty series list", f"{path}.series", 'e.g. [{"label": "a", "x": [0, 1], "y": [1, 2]}]')
    total = 0
    for i, s in enumerate(series):
        for key in ("x", "y", "z"):
            v = s.get(key) if isinstance(s, dict) else None
            if isinstance(v, dict):
                f = guard.check(v.get("npz", ""))
                if f.suffix != ".npz" or not isinstance(v.get("key"), str):
                    raise TomoHubError("invalid_value", 'file data must look like {"npz": "/abs/file.npz", "key": "name"}', f"{path}.series.{i}.{key}")
            else:
                try:
                    total += _count(v)
                except (TypeError, ValueError) as e:
                    raise TomoHubError("invalid_value", f"{key} is not numeric: {e}", f"{path}.series.{i}.{key}")
    if total > MAX_INLINE_NUMBERS:
        raise TomoHubError("too_much_inline_data", f"{total} inline numbers; the limit is {MAX_INLINE_NUMBERS}", f"{path}.series",
                           'save the arrays with np.savez under an allowed root and refer to them as {"npz": "/abs/file.npz", "key": "name"}')


def _resolve(v, guard):
    if isinstance(v, dict):
        with np.load(guard.check(v["npz"])) as z:
            if v["key"] not in z:
                raise TomoHubError("not_found", f"key {v['key']!r} not in {v['npz']}", "plot.series", f"keys: {list(z)}")
            return np.asarray(z[v["key"]], float)
    return None if v is None else np.asarray(v, float)


def draw_plot(spec, guard, size) -> Rendered:
    fig = new_figure(size)
    ax = fig.add_axes((0.12, 0.14, 0.84, 0.74))
    ax._th_name = "plot"
    kind = spec["type"]
    for s in spec["series"]:
        x, y, z = (_resolve(s.get(k), guard) for k in ("x", "y", "z"))
        for a in (x, y, z):
            if a is not None and a.size > MAX_POINTS:
                raise TomoHubError("too_big", f"series has {a.size} points; the limit is {MAX_POINTS}", "plot.series", "decimate or bin it first")
        lab = s.get("label")
        if kind == "line": ax.plot(x if x is not None else np.arange(len(y)), y, label=lab, lw=1.3)
        elif kind == "scatter": ax.scatter(x if x is not None else np.arange(len(y)), y, label=lab, s=s.get("size", 12))
        elif kind == "bar": ax.bar(x if x is not None else np.arange(len(y)), y, label=lab, alpha=0.8)
        elif kind == "hist": ax.hist(y, bins=s.get("bins", 50), label=lab, alpha=0.7)
        else:
            im = ax.imshow(z if z is not None else y, aspect="auto", origin="lower", cmap=s.get("cmap", "viridis")); fig.colorbar(im, ax=ax, fraction=0.04)
    ax.set_title(spec.get("title", ""), fontsize=10); ax.set_xlabel(spec.get("xlabel", ""), fontsize=9); ax.set_ylabel(spec.get("ylabel", ""), fontsize=9)
    for axis in ("x", "y"):
        if spec.get(f"{axis}scale") in ("log", "linear"):
            getattr(ax, f"set_{axis}scale")(spec[f"{axis}scale"])
    ax.tick_params(labelsize=8)
    if kind != "heatmap" and any(s.get("label") for s in spec["series"]):
        ax.legend(fontsize=8)
    return finish(fig)


def draw_reproj_curve(series, size, title, xlabel, current=None, flagged=(), ylabel="residual RMS (attenuation)", extra=None) -> Rendered:
    """Projection error against projection index (or row, or column). `series` = [(label, x, y, colour, linestyle)]; `flagged` = x values drawn as red ticks on the
    baseline (projections the Recipe did not use); `current` = a dashed vertical line (the browser moves it itself)."""
    fig = new_figure(size)
    ax = fig.add_axes((0.11, 0.14, 0.86, 0.74))
    ax._th_name = "stats"
    for label, x, y, colour, ls in series:
        ax.plot(x, y, label=label, lw=1.0, color=colour, ls=ls)
    for i in flagged:
        ax.axvline(i, color="red", alpha=0.35, lw=1)
    if current is not None:
        ax.axvline(current, color="black", lw=0.8, ls="--")
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_xlabel(xlabel, fontsize=8); ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_ylim(bottom=0)
    if len(series) > 1 or series[0][0]:
        ax.legend(fontsize=7, loc="upper right")
    return finish(fig)


def compose_pair(a: np.ndarray, b: np.ndarray, mode: str, split: float = 0.5, cell: int = 64) -> np.ndarray:
    """One picture from two planes of the same shape: `curtain` = a left of the divider (a fraction `split` of the width), b right of it; `checker` = squares of `cell` pixels
    alternating a, b (a in the top-left square)."""
    out = a.copy()
    if mode == "curtain":
        c = int(round(split * a.shape[1]))
        out[:, c:] = b[:, c:]
    else:
        yy, xx = np.indices(a.shape)
        out = np.where(((yy // cell) + (xx // cell)) % 2 == 0, a, b)
    return out


def curtain_png(a: bytes, b: bytes, split: float, labels: tuple) -> bytes:
    """Two rendered pictures of the same size as one: `a` left of the divider (a fraction `split` of the width), `b` right of it, the divider drawn and both sides named."""
    from PIL import Image, ImageDraw
    ia, ib = (np.asarray(Image.open(io.BytesIO(x)).convert("RGB")) for x in (a, b))
    im = Image.fromarray(compose_pair(ia, ib, "curtain", split))
    d = ImageDraw.Draw(im)
    c = int(round(split * im.width))
    d.line([(c, 0), (c, im.height)], fill=(255, 255, 255), width=2)
    for text, x in ((str(labels[0]), 6), (str(labels[1]), im.width - 6 - int(d.textlength(str(labels[1]))))):
        d.rectangle([x - 3, 4, x + int(d.textlength(text)) + 3, 19], fill=(0, 0, 0))
        d.text((x, 6), text, fill=(255, 255, 255))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def draw_spectrum(series, size, title, ylabel, logy=True, hlines=(), ylim=None) -> Rendered:
    """Curves against spatial frequency (cycles per voxel, 0 to Nyquist 0.5). `series` = [(label, f, y, colour)]; `hlines` = [(y, label)] reference levels."""
    fig = new_figure(size)
    ax = fig.add_axes((0.11, 0.14, 0.86, 0.74))
    for label, f, y, colour in series:
        ax.plot(f, y, label=label, lw=1.1, color=colour)
    for y, label in hlines:
        ax.axhline(y, color="grey", lw=0.7, ls=":")
        ax.text(0.5, y, label, fontsize=6, color="grey", ha="right", va="bottom")
    if logy:
        ax.set_yscale("log")
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlim(0, 0.5)
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_xlabel("spatial frequency (cycles per voxel; 0.5 = Nyquist)", fontsize=8); ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25, lw=0.5)
    if series:
        ax.legend(fontsize=7, loc="upper right")
    return finish(fig)


def draw_reproj_image(measured, fit, residual, size, title, lim, rlim, cmap="gray", flag=None) -> Rendered:
    """Measured | re-projection | residual of one projection, stacked (detectors are wide and short). The first two share `lim`, the residual has the symmetric `rlim`."""
    fig = new_figure(size)
    names = ["measured", "re-projection", "residual (measured - re-projection)"]
    imgs = [measured, fit, residual]
    n = sum(a is not None for a in imgs)
    k = 0
    for name, img, (lo, hi), cm in zip(names, imgs, (lim, lim, (-rlim, rlim)), (cmap, cmap, "coolwarm")):
        if img is None:
            continue
        ax = fig.add_axes((0.01, 0.02 + (n - 1 - k) * 0.94 / n, 0.86, 0.94 / n - 0.05))
        if k == 0:
            ax._th_name = "image"
        im = ax.imshow(img, cmap=cm, vmin=lo, vmax=hi, aspect="auto", interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(name if k else f"{title}   {name}", fontsize=8, loc="left", pad=2)
        cax = fig.add_axes((0.89, 0.02 + (n - 1 - k) * 0.94 / n, 0.02, 0.94 / n - 0.05))
        fig.colorbar(im, cax=cax); cax.tick_params(labelsize=6)
        k += 1
    if flag:
        fig.text(0.015, 0.975, flag[0], color=flag[1], fontsize=10, fontweight="bold", va="top")
    return finish(fig)
