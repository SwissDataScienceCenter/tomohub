"""Scan: one acquisition's projections, dark and flat frames, angles and Geometry, read lazily through a Reader.

The Scan's analysis state is one JSON document (`scan.json`, see workspace.py): where the data is and how to read it, plus what the
user or agent decided (Detector mask, Selection, Rotation centre, notes). The viewer proposes such a document from what it finds
(`propose`); a person or the agent confirms it. Nothing about a Scan depends on the project that produced it.
"""
import glob
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import detmask, display, selection
from .errors import TomoHubError

SCHEMA = 1


def natural_key(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


class TiffFolderReader:
    """A folder of single-frame TIFFs sorted by name: darks, leading flats, projections, optional trailing flats, given as half-open
    index ranges into the sorted file list."""
    kind = "tiff_folder"

    def __init__(self, cfg: dict):
        import tifffile
        self._tf = tifffile
        self.path = cfg["path"]
        self.files = sorted(glob.glob(os.path.join(self.path, cfg.get("pattern", "*.tif"))), key=natural_key)
        if not self.files:
            raise TomoHubError("no_files", f"no files match {cfg.get('pattern', '*.tif')} in {self.path}", "scan.source.path", "check the folder and the pattern")
        self.r = {k: tuple(cfg[k]) for k in ("darks", "flats", "projections") if cfg.get(k)}
        self.r["trailing_flats"] = tuple(cfg["trailing_flats"]) if cfg.get("trailing_flats") else None
        for k, v in self.r.items():
            if v is not None and not (0 <= v[0] <= v[1] <= len(self.files)):
                raise TomoHubError("bad_range", f"{k} range {list(v)} outside the {len(self.files)} files", f"scan.source.{k}", f"ranges are half-open indices into the {len(self.files)} sorted files")
        first = self._tf.imread(self.files[self.r["projections"][0]])
        self.shape, self.dtype = first.shape, first.dtype

    @property
    def n(self) -> int:
        a, b = self.r["projections"]
        return b - a

    def _read(self, k: int) -> np.ndarray:
        return self._tf.imread(self.files[k])

    def projection(self, i: int) -> np.ndarray:
        return self._read(self.r["projections"][0] + i)

    def frames(self, which: str) -> np.ndarray:
        rng = self.r.get(which)
        if rng is None or rng[1] <= rng[0]:
            return np.zeros((0,) + self.shape, np.float32)
        return np.stack([self._read(k) for k in range(*rng)]).astype(np.float32)


class Hdf5Reader:
    """HDF5 with the projections as (N, H, W) and optional dark and flat stacks (N_d, H, W), (N_f, H, W)."""
    kind = "hdf5"

    def __init__(self, cfg: dict):
        import h5py
        self.path = cfg["path"]
        self._f = h5py.File(self.path, "r")
        try:
            self._d = self._f[cfg["data"]]
        except KeyError:
            raise TomoHubError("no_dataset", f"{cfg['data']} not in {self.path}", "scan.source.data", f"datasets: {list(self._f.keys())}")
        self._dark = self._f[cfg["dark"]] if cfg.get("dark") else None
        self._flat = self._f[cfg["flat"]] if cfg.get("flat") else None
        self._flat_end = self._f[cfg["trailing_flat"]] if cfg.get("trailing_flat") else None
        self.shape, self.dtype = tuple(self._d.shape[1:]), self._d.dtype

    @property
    def n(self) -> int:
        return int(self._d.shape[0])

    def projection(self, i: int) -> np.ndarray:
        return np.asarray(self._d[i])

    def frames(self, which: str) -> np.ndarray:
        ds = {"darks": self._dark, "flats": self._flat, "trailing_flats": self._flat_end}.get(which)
        return np.zeros((0,) + self.shape, np.float32) if ds is None else np.asarray(ds).astype(np.float32)


class NoProjectionsReader:
    """A Workspace with no projections (Reconstruction-only work): volumes are imported into it, nothing can be reconstructed from it."""
    kind = "none"
    n, shape, dtype, r = 0, (0, 0), np.dtype("float32"), {}

    def __init__(self, cfg: dict):
        pass

    def projection(self, i: int) -> np.ndarray:
        raise no_projections()

    def frames(self, which: str) -> np.ndarray:
        return np.zeros((0, 0, 0), np.float32)


def no_projections(name: str | None = None) -> TomoHubError:
    return TomoHubError("no_projections", f"{'this Workspace' if name is None else name} has no projections (Reconstruction-only)", "sources.scan",
                        "it can show, compare, Fourier-transform and film its volumes (slice, viewer, ortho, volume3d, spectrum, slice_error panels; run_job fourier and movie; "
                        "analyze compare_recons / spectrum); projection panels, reconstruct, reproject and the rotation centre need a Workspace opened from a scan")


READERS = {"tiff_folder": TiffFolderReader, "hdf5": Hdf5Reader, "none": NoProjectionsReader}   # a Reader the agent writes registers here (reload_sources)


def angles_from(spec: dict, n: int):
    a = spec.get("angles")
    if a is None:
        return None
    k = a.get("kind")
    if k == "list":
        v = np.asarray(a["values"], float)
        if v.size != n:
            raise TomoHubError("angle_count", f"{v.size} angles for {n} projections", "angles.values", "give one angle per projection")
        return v
    if k == "linspace":
        return np.linspace(a["start"], a["stop"], n, endpoint=bool(a.get("endpoint", False)))
    if k == "step":
        return a["start"] + a["step"] * np.arange(n)
    raise TomoHubError("bad_angles", f"unknown angles kind {k!r}", "angles.kind", "use 'list', 'linspace' or 'step'")


class Scan:
    def __init__(self, spec: dict):
        self.spec = spec
        src = spec["source"]
        try:
            self.reader = READERS[src["kind"]](src)
        except KeyError as e:
            if str(e).strip("'") == src.get("kind"):
                raise TomoHubError("unknown_reader", f"no Reader for {src.get('kind')!r}", "source.kind", f"available: {sorted(READERS)}; for another format the agent writes a Reader")
            raise
        self.n, self.shape = self.reader.n, tuple(self.reader.shape)
        self.angles = angles_from(spec, self.n)
        self._cache = {}

    # ---- calibration frames
    def _mean_frames(self, which):
        if which not in self._cache:
            f = self.reader.frames(which)
            self._cache[which] = f.mean(axis=0) if len(f) else None
        return self._cache[which]

    @property
    def dark(self) -> np.ndarray:
        d = self._mean_frames("darks")
        return d if d is not None else np.zeros(self.shape, np.float32)

    def flat(self, which: str = "mean") -> np.ndarray:
        lead, trail = self._mean_frames("flats"), self._mean_frames("trailing_flats")
        if which == "leading" and lead is not None:
            return lead
        if which == "trailing" and trail is not None:
            return trail
        if which == "mean":
            have = [f for f in (lead, trail) if f is not None]
            if have:
                return sum(have) / len(have)
        raise TomoHubError("no_flat", f"no {which} flat frames in this Scan", "flat", f"choose one of {[k for k, v in (('leading', lead), ('trailing', trail)) if v is not None]}")

    def flat_report(self) -> dict:
        """Do the leading and trailing flats differ? (In the compression-paper scans they are identical copies.)"""
        lead, trail = self._mean_frames("flats"), self._mean_frames("trailing_flats")
        if lead is None or trail is None:
            return {"leading": lead is not None, "trailing": trail is not None}
        d = np.abs(lead - trail)
        return {"leading": True, "trailing": True, "max_abs_diff_counts": float(d.max()), "mean_abs_diff_counts": float(d.mean()), "identical": bool(d.max() == 0)}

    # ---- projections
    @property
    def detector_mask(self) -> np.ndarray:
        return detmask.build(self.spec.get("detector_mask"), self.shape)

    @property
    def has_projections(self) -> bool:
        return self.n > 0

    def raw(self, i: int) -> np.ndarray:
        if self.n == 0:
            raise no_projections(self.spec.get("name"))
        if not 0 <= i < self.n:
            raise TomoHubError("index_out_of_range", f"projection {i} outside 0..{self.n - 1}", "projection", f"projection indices run from 0 to {self.n - 1}")
        return self.reader.projection(i)

    def image(self, i: int, mode: str = "attenuation", flat: str = "mean") -> np.ndarray:
        """One Projection in a Display mode, with the Detector mask filled. float32 (H, W)."""
        if mode not in display.MODES:
            raise TomoHubError("bad_mode", f"unknown display mode {mode!r}", "mode", f"use one of {list(display.MODES)}")
        p = self.raw(i).astype(np.float32)
        m = self.detector_mask
        if m.any():
            p = detmask.fill(p, m)
        if mode == "counts":
            return p
        return display.apply(mode, p, self.dark, self.flat(flat))

    def selected(self) -> np.ndarray:
        return selection.resolve(self.spec.get("selection"), self.n, self.angles)

    def read_many(self, indices, mode="counts", flat="mean", workers=8, row_slice=None) -> np.ndarray:
        """Stack of Projections (len(indices), H, W) or (len(indices), rows, W), read with parallel threads."""
        def one(i):
            a = self.image(int(i), mode, flat)
            return a if row_slice is None else a[row_slice]
        with ThreadPoolExecutor(workers) as ex:
            return np.stack(list(ex.map(one, indices)))

    def summary(self) -> dict:
        # flats: presence only; comparing them (flat_report) reads every flat frame
        a = self.angles
        return {"name": self.spec.get("name"), "n_projections": self.n, "detector_shape": list(self.shape), "dtype": str(self.reader.dtype),
                "angles": None if a is None else {"first": float(a[0]), "last": float(a[-1]), "range_deg": float(a[-1] - a[0])},
                "geometry": self.spec.get("geometry"), "pixel_size_um": self.spec.get("pixel_size_um"),
                "flats": {"leading": bool(self.reader.r.get("flats")) if hasattr(self.reader, "r") else True, "trailing": bool(getattr(self.reader, "r", {}).get("trailing_flats")) if hasattr(self.reader, "r") else self.reader._flat_end is not None}, "selection": selection.describe(self.spec.get("selection"), self.n, self.angles),
                "detector_mask": {"pixels": len((self.spec.get("detector_mask") or {}).get("pixels", [])), "regions": len((self.spec.get("detector_mask") or {}).get("regions", []))},
                "rotation_centre": self.spec.get("rotation_centre")}


def volume_only_spec(name: str, **kw) -> dict:
    """The scan.json of a Reconstruction-only Workspace: no projections, no angles; volumes are imported into it."""
    return new_spec(name, {"kind": "none"}, **kw)


def new_spec(name: str, source: dict, **kw) -> dict:
    spec = {"schema": SCHEMA, "name": name, "source": source, "angles": None, "geometry": {"kind": "parallel"}, "pixel_size_um": None,
            "detector_mask": {"pixels": [], "regions": []}, "selection": [], "rotation_centre": None, "notes": []}
    spec.update(kw)
    return spec


def propose_tiff_folder(path: str) -> dict:
    """Propose a scan.json for a folder of TIFFs from its file count and, if present, a beamline `.log` text file (counts of darks, flats,
    projections; angular step). Every line of evidence is listed under `evidence`; the result is a proposal for a person to confirm."""
    files = sorted(glob.glob(os.path.join(path, "*.tif")), key=natural_key)
    ev, nd, nf, npj, step, a0 = [], None, None, None, None, 0.0
    for lf in sorted(glob.glob(os.path.join(path, "*.log"))):
        if lf.endswith("_orig.log"):
            continue
        txt = open(lf, errors="replace").read()
        for key, name in (("Number of darks", "nd"), ("Number of flats", "nf"), ("Number of projections", "np"), ("Angular step", "step"), ("Rot Y min position", "a0")):
            m = re.search(rf"{re.escape(key)}[^:]*:\s*([-+0-9.eE]+)", txt)
            if m:
                v = float(m.group(1))
                if name == "nd": nd = int(v)
                elif name == "nf": nf = int(v)
                elif name == "np": npj = int(v)
                elif name == "step": step = v
                else: a0 = v
                ev.append(f"{os.path.basename(lf)}: {key} = {m.group(1)}")
    if None in (nd, nf, npj):
        raise TomoHubError("cannot_propose", f"found {len(files)} TIFFs but no log giving the counts of darks, flats and projections", "path",
                           "write the scan.json by hand: source.darks / flats / projections as half-open index ranges into the sorted files")
    src = {"kind": "tiff_folder", "path": path, "pattern": "*.tif", "darks": [0, nd], "flats": [nd, nd + nf], "projections": [nd + nf, nd + nf + npj]}
    extra = len(files) - (nd + nf + npj)
    if extra > 0:
        src["trailing_flats"] = [nd + nf + npj, len(files)]
        ev.append(f"{extra} files after the projections, assumed to be trailing flats")
    spec = new_spec(os.path.basename(path.rstrip("/")), src, angles={"kind": "step", "start": a0, "step": step} if step else None)
    spec["proposed"] = True
    spec["evidence"] = ev
    return spec
