"""Reconstruction-only work: a Workspace with no projections, volumes imported into it. What works (viewer, ortho, spectrum, Fourier, movies, comparisons), what is refused with
`no_projections` (projection panels, reconstruct, reproject, rotation centre), the import formats, and the browser with its projection controls hidden."""
import json
import time

import numpy as np
import pytest

from tomohub import recons
from tomohub.errors import TomoHubError
from tomohub.hub import Hub
from tomohub.scene import SceneError


def phantom(shape=(12, 40, 48), seed=0):
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.mgrid[:shape[0], :shape[1], :shape[2]]
    v = (((zz - 6) / 5.0) ** 2 + ((yy - 20) / 14.0) ** 2 + ((xx - 24) / 16.0) ** 2 < 1).astype(np.float32)
    return v + 0.02 * rng.normal(size=shape).astype(np.float32)


@pytest.fixture
def hub(tmp_path):
    return Hub(workspace_root=str(tmp_path / "ws"), scene_path=str(tmp_path / "scene.json"), read_roots=[str(tmp_path)])


def wait(h, jid, tries=900):
    for _ in range(tries):
        p = h.jobs_info("poll", jid)
        if p["state"] in ("done", "failed", "cancelled", "interrupted"):
            return p
        time.sleep(0.1)
    raise AssertionError(f"{jid} still {p['state']}")


def pids(h, t):
    return [k for k, p in h.scene.state["panels"].items() if p["type"] == t]


def imported(hub, tmp_path, v=None, name="v.npy", ws="rv", **kw):
    v = phantom() if v is None else v
    np.save(tmp_path / name, v)
    out = hub.import_volume(ws, str(tmp_path / name), **kw)
    assert wait(hub, out["id"])["state"] == "done"
    return out["id"], v


def test_an_imported_npy_becomes_a_finished_volume_in_a_new_workspace_without_projections(hub, tmp_path):
    np.save(tmp_path / "v.npy", phantom())
    dry = hub.import_volume("rv", str(tmp_path / "v.npy"), dry_run=True)
    assert dry["dry_run"] and dry["creates_workspace"] and dry["volume"]["shape"] == [12, 40, 48]
    assert not (tmp_path / "ws" / "rv").exists()                                             # a dry run writes nothing
    out = hub.import_volume("rv", str(tmp_path / "v.npy"))
    assert out["created_workspace"] and out["opened"] and out["id"] == "r1"
    assert wait(hub, "r1")["state"] == "done"
    hub.apply({"sources": {"scan": {"workspace": "rv"}}})
    st = hub.status()
    assert st["scan"]["n_projections"] == 0 and st["scan"]["detector_shape"] == [0, 0] and st["scan"]["angles"] is None
    r = {x["id"]: x for x in st["reconstructions"]}["r1"]
    assert r["kind"] == "imported" and r["state"] == "done" and r["shape"] == [12, 40, 48] and r["source"].endswith("v.npy")
    ws = hub.scan.workspace.root
    vol = np.load(f"{ws}/recons/r1/volume.npy")
    assert vol.dtype == np.float32 and np.array_equal(vol, phantom())
    meta = json.load(open(f"{ws}/recons/r1/meta.json"))
    assert meta["range"][0] < meta["range"][1] and meta["imported"]["dtype"] == "float32"
    assert [x["id"] for x in recons.finished(ws)] == ["r1"]


def test_the_viewer_ortho_and_spectrum_work_without_projections(hub, tmp_path):
    rid, v = imported(hub, tmp_path)
    hub.apply({"sources": {"scan": {"workspace": "rv"}}, "panels": {"new:v": {"type": "viewer", "params": {"recon": rid}}, "new:s": {"type": "spectrum"},
                                                                    "new:o": {"type": "ortho"}}})
    for _ in range(100):
        if hub.volume_meta(rid)["pyramid"]["state"] == "done":
            break
        time.sleep(0.1)
    assert hub.volume_meta(rid)["shape"] == [12, 40, 48]
    for t in ("viewer", "spectrum", "ortho"):
        r = hub.snapshot(pids(hub, t)[0], 320, 240)[0]
        assert r.png[:4] == b"\x89PNG"
    d = hub.describe(pids(hub, "viewer")[0])
    assert d["recon"] == rid and d["volume_range"]
    # the colour range is the volume's own, the Cursor is a voxel of it
    assert hub.scene.state["global"]["projection"] == 0


def test_two_imported_volumes_can_be_compared_and_fourier_transformed(hub, tmp_path):
    a, va = imported(hub, tmp_path, phantom(seed=1), "a.npy")
    b, vb = imported(hub, tmp_path, phantom(seed=2), "b.npy")
    assert (a, b) == ("r1", "r2")
    hub.apply({"sources": {"scan": {"workspace": "rv"}}})
    cmp = hub.analyze("compare_recons", params={"a": a, "b": b})
    assert abs(cmp["rmse"] - float(np.sqrt(((va - vb) ** 2).mean()))) < 0.05 * cmp["rmse"]            # compare_recons scores inside the field of view only
    f = hub.run_job("fourier", {"recon": a, "backend": "numpy"})["id"]
    assert wait(hub, f)["state"] == "done"
    assert {x["id"]: x["kind"] for x in hub.status()["reconstructions"]} == {"r1": "imported", "r2": "imported", "f1": "fourier"}
    sp = hub.analyze("spectrum", params={"recons": [a, b], "against": a, "slices": 2})
    assert sp and "error" not in sp


def test_movies_of_slices_and_a_turntable_work_but_a_projection_sweep_is_refused(hub, tmp_path):
    rid, _ = imported(hub, tmp_path)
    hub.apply({"sources": {"scan": {"workspace": "rv"}}, "panels": {"new:v": {"type": "viewer", "params": {"recon": rid}}}})
    pid = pids(hub, "viewer")[0]
    for _ in range(100):
        if hub.volume_meta(rid)["pyramid"]["state"] == "done":
            break
        time.sleep(0.1)
    ok = hub.run_job("movie", {"panels": [pid], "sweep": {"kind": "slices", "axis": "z", "from": 0, "to": 4, "step": 1}, "size": [128, 128], "format": "gif", "dry_run": True})
    assert ok["dry_run"] and ok["frames"] == 5
    with pytest.raises(TomoHubError) as e:
        hub.run_job("movie", {"panels": [pid], "sweep": {"kind": "projections", "from": 0, "to": 4, "step": 1}, "size": [128, 128]})
    assert e.value.code == "no_projections"


def test_everything_that_needs_projections_says_so(hub, tmp_path):
    rid, _ = imported(hub, tmp_path)
    hub.apply({"sources": {"scan": {"workspace": "rv"}}, "panels": {"new:p": {"type": "projection"}, "new:c": {"type": "centre"}}})
    for what, call in (("reconstruct", lambda: hub.run_job("reconstruct", {})), ("reproject", lambda: hub.run_job("reproject", {"recon": rid})),
                       ("rotation_centre", lambda: hub.analyze("rotation_centre", params={})), ("outlier_frames", lambda: hub.analyze("outlier_frames")),
                       ("probe", lambda: hub.probe(pids(hub, "projection")[0], {"pixel": [0, 0]})), ("describe", lambda: hub.describe(pids(hub, "projection")[0]))):
        with pytest.raises(TomoHubError) as e:
            call()
        assert e.value.code == "no_projections", what
        assert "Reconstruction-only" in e.value.message and e.value.hint
    for t in ("projection", "centre"):                                                         # panels show a message, never an error page
        assert hub.snapshot(pids(hub, t)[0], 320, 240)[0].png[:4] == b"\x89PNG"
    with pytest.raises(SceneError):
        hub.apply({"global": {"projection": 3}})


def test_an_imported_volume_can_join_a_workspace_that_has_projections(hub, tmp_path):
    from tomohub.synthetic import make_phantom_scan
    spec, _ = make_phantom_scan(str(tmp_path / "ph"), n_proj=40, shape=(4, 32), centre=15.5, disks=((0.0, 0.0, 0.3, 0.02),), stop=180.0, endpoint=False)
    hub.open_scan("ph", spec=spec)
    np.save(tmp_path / "ext.npy", phantom((4, 32, 32)))
    out = hub.import_volume("ph", str(tmp_path / "ext.npy"))
    assert not out["created_workspace"] and wait(hub, out["id"])["state"] == "done"
    hub.apply({"sources": {"scan": {"workspace": "ph"}}})
    assert hub.status()["scan"]["n_projections"] == 40
    with pytest.raises(TomoHubError) as e:                                                     # an imported volume is not a Reconstruction of this Scan
        hub.run_job("reproject", {"recon": out["id"]})
    assert e.value.code == "not_a_reconstruction"


def test_formats_hdf5_tiff_stack_tiff_folder_and_the_refusals(hub, tmp_path):
    import h5py
    import tifffile
    v = phantom((6, 20, 24)).astype(np.float32)
    with h5py.File(tmp_path / "v.h5", "w") as f:
        f.create_dataset("entry/vol", data=v)
    with pytest.raises(TomoHubError) as e:
        hub.import_volume("h", str(tmp_path / "v.h5"))
    assert e.value.code == "no_dataset" and "entry/vol" in e.value.hint
    tifffile.imwrite(tmp_path / "v.tif", (v * 1000).astype(np.uint16))
    (tmp_path / "slices").mkdir()
    for k in range(6):
        tifffile.imwrite(tmp_path / "slices" / f"s{k:03d}.tif", (v[k] * 1000).astype(np.uint16))
    for i, (path, kw) in enumerate([(tmp_path / "v.h5", {"dataset": "entry/vol"}), (tmp_path / "v.tif", {}), (tmp_path / "slices", {})]):
        out = hub.import_volume("fmt", str(path), **kw)
        assert wait(hub, out["id"])["state"] == "done"
        got = np.load(f"{hub.workspace_root}/fmt/recons/{out['id']}/volume.npy")
        assert got.shape == v.shape
        want = v if i == 0 else (v * 1000).astype(np.uint16).astype(np.float32)           # HDF5 float32 as is; TIFFs are integers, stored as float32
        np.testing.assert_array_equal(got, want)
    np.save(tmp_path / "flat.npy", np.zeros((4, 4)))
    for bad, code in ((tmp_path / "flat.npy", "bad_volume"), (tmp_path / "x.txt", "bad_format")):
        (tmp_path / "x.txt").write_text("hi")
        with pytest.raises(TomoHubError) as e:
            hub.import_volume("bad", str(bad))
        assert e.value.code == code
    assert not (tmp_path / "ws" / "bad").exists()                                              # a refused import creates nothing
    with pytest.raises(TomoHubError) as e:
        hub.import_volume("bad", "/etc/hostname")
    assert e.value.code in ("path_not_allowed", "bad_format")


def test_link_symlinks_a_float32_npy_and_refuses_other_dtypes(hub, tmp_path):
    rid, v = imported(hub, tmp_path, link=True)
    p = f"{hub.workspace_root}/rv/recons/{rid}/volume.npy"
    import os
    assert os.path.islink(p) and np.array_equal(np.load(p), v)
    np.save(tmp_path / "f64.npy", v.astype(np.float64))
    out = hub.import_volume("rv", str(tmp_path / "f64.npy"), link=True)
    st = wait(hub, out["id"])
    assert st["state"] == "failed" and "float32" in (hub.jobs_info("poll", out["id"])["log_tail"] + str(st))


def test_the_page_hides_the_projection_controls_and_draws_the_volume(tmp_path):
    import os
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", "/myhome/tt_viewer/.browsers")
    from test_3d import pw
    from test_e2e import free_port, http, start, stop
    ws, ui, mp = tmp_path / "ws", free_port(), free_port()
    h = Hub(str(ws), read_roots=[str(tmp_path)])
    np.save(tmp_path / "v.npy", phantom((16, 48, 48)))
    rid = h.import_volume("rv", str(tmp_path / "v.npy"))["id"]
    assert wait(h, rid)["state"] == "done"
    for _ in range(100):
        if h.volume_meta(rid)["pyramid"]["state"] == "done":
            break
        time.sleep(0.1)
    proc = start(ws, tmp_path, ui, mp, tmp_path / "s.log")
    try:
        http(ui, "apply", {"patch": {"sources": {"scan": {"workspace": "rv"}}, "panels": {"new:v": {"type": "viewer", "params": {"recon": rid}}}}})
        with pw.sync_playwright() as p:
            br = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = br.new_page(viewport={"width": 1300, "height": 900}); errors = []
            pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None); pg.on("pageerror", lambda e: errors.append(str(e)))
            pg.goto(f"http://127.0.0.1:{ui}/")
            pg.wait_for_function("document.querySelectorAll('[data-vc]').length >= 3", timeout=30000)
            time.sleep(1.5)
            hidden = pg.evaluate("""() => ({slider: getComputedStyle(document.getElementById('slider').parentElement).display, mode: getComputedStyle(document.getElementById('mode').parentElement).display,
                flat: getComputedStyle(document.getElementById('flat').parentElement).display, status: document.getElementById('status').textContent,
                add: [...document.getElementById('add').options].filter(o => !o.hidden).map(o => o.value || o.text)})""")
            assert hidden["slider"] == hidden["mode"] == hidden["flat"] == "none", hidden
            assert "reconstruction-only" in hidden["status"] and "0 projections" not in hidden["status"], hidden["status"]
            assert not {"projection", "sinogram", "frame_stats", "centre", "reproj"} & set(hidden["add"]) and {"viewer", "ortho", "volume3d", "spectrum"} <= set(hidden["add"]), hidden["add"]
            title = pg.inner_text("body")
            assert "(imported volume)" in title and "centre null" not in title, title     # an imported volume has no centre or filter to name
            assert not errors, errors
    finally:
        stop(proc)


def test_coronal_and_sagittal_canvases_split_the_axial_height_whatever_their_shape(tmp_path):
    """A thin volume's coronal/sagittal planes are short; their canvases are still half the axial plane's height each (the plane is centred in it), so zooming has room."""
    import os
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", "/myhome/tt_viewer/.browsers")
    from test_3d import pw
    from test_e2e import free_port, http, start, stop
    ws, ui, mp = tmp_path / "ws", free_port(), free_port()
    h = Hub(str(ws), read_roots=[str(tmp_path)])
    thin = np.zeros((12, 96, 96), np.float32)
    thin[2:10, 20:76, 20:76] = 1.0                                                              # a slab: bright across the middle rows of the coronal and sagittal planes
    thin += 0.01 * np.random.default_rng(0).normal(size=thin.shape).astype(np.float32)
    np.save(tmp_path / "thin.npy", thin)
    rid = h.import_volume("rv", str(tmp_path / "thin.npy"))["id"]
    assert wait(h, rid)["state"] == "done"
    for _ in range(100):
        if h.volume_meta(rid)["pyramid"]["state"] == "done":
            break
        time.sleep(0.1)
    proc = start(ws, tmp_path, ui, mp, tmp_path / "s.log")
    try:
        http(ui, "apply", {"patch": {"sources": {"scan": {"workspace": "rv"}}, "panels": {"new:a": {"type": "viewer", "grid": {"row": 0, "col": 0, "w": 2, "h": 1}, "params": {"recon": rid}}}}})
        with pw.sync_playwright() as p:
            pg = p.chromium.launch().new_page(viewport={"width": 1300, "height": 1000})
            pg.goto(f"http://127.0.0.1:{ui}/")
            pg.wait_for_function("document.querySelectorAll('[data-vc]').length >= 3", timeout=30000)
            time.sleep(1.5)
            box = lambda a: pg.evaluate(f"(() => {{ const e = document.querySelector('[data-vp=\"p1:{a}\"]').getBoundingClientRect(), c = document.querySelector('[data-vc=\"p1:{a}\"]').getBoundingClientRect(); return [e.top, e.bottom, c.width, c.height]; }})()")
            z, y, x = box("z"), box("y"), box("x")
            assert abs(y[3] - x[3]) <= 1 and y[3] > 0.3 * z[3]                                   # the same, and far taller than the 12/96 voxels of the plane would need
            assert abs(x[1] - z[1]) <= 2 and abs(y[0] - z[0]) <= 2                                # the right column starts and ends with the axial plane
            assert abs(y[2] - x[2]) <= 1
            sample = """() => { const c = document.querySelector("canvas[data-vc='p1:y']"), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data, W = c.width, H = c.height;
                const row = y => { let n = 0; for (let x = 0; x < W; x++) if (d[(y * W + x) * 4] > 90) n++; return n / W; }; return {top: row(Math.round(H * 0.08)), mid: row(Math.round(H * 0.5)), H}; }"""
            for _ in range(60):                                                                   # tiles arrive and are drawn
                rows = pg.evaluate(sample)
                if rows["mid"] > 0.2:
                    break
                time.sleep(0.25)

            assert rows["top"] < 0.02 and rows["mid"] > 0.2, rows                                    # the plane sits in the middle of its canvas, the rest is background
    finally:
        stop(proc)


def test_a_single_slice_shows_one_view_and_a_thick_volume_still_shows_three(tmp_path):
    """A volume with one slice has nothing to show in its side views (they would be one voxel thin): the slice viewer then shows the one plane, over the whole panel."""
    import os
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", "/myhome/tt_viewer/.browsers")
    from test_3d import pw
    from test_e2e import free_port, http, start, stop
    ws, ui, mp = tmp_path / "ws", free_port(), free_port()
    h = Hub(str(ws), read_roots=[str(tmp_path)])
    ids = {}
    for name, shape in (("one", (1, 48, 64)), ("thick", (12, 48, 64))):
        np.save(tmp_path / f"{name}.npy", phantom(shape))
        ids[name] = h.import_volume("rv", str(tmp_path / f"{name}.npy"))["id"]
        assert wait(h, ids[name])["state"] == "done"
    proc = start(ws, tmp_path, ui, mp, tmp_path / "s.log")
    try:
        for _ in range(300):                                                                       # a loaded machine takes a while before the page's port answers
            try:
                http(ui, "apply", {"patch": {"sources": {"scan": {"workspace": "rv"}}, "panels": {"new:a": {"type": "viewer", "params": {"recon": ids["one"]}}, "new:b": {"type": "viewer", "params": {"recon": ids["thick"]}}}}})
                break
            except OSError:
                time.sleep(0.5)
        with pw.sync_playwright() as p:
            pg = p.chromium.launch().new_page(viewport={"width": 1400, "height": 1000}); errors = []
            pg.on("pageerror", lambda e: errors.append(str(e)))
            pg.goto(f"http://127.0.0.1:{ui}/")
            pg.wait_for_function("document.querySelectorAll('[data-vc]').length >= 6", timeout=60000)
            for _ in range(60):
                shown = pg.evaluate("""() => Object.fromEntries(['p1', 'p2'].map(pid => [pid, [...document.querySelectorAll(`[data-vp^="${pid}:"]`)].filter(e => e.offsetHeight > 0).map(e => [e.dataset.vp.split(':')[1], Math.round(e.getBoundingClientRect().width), Math.round(e.querySelector('canvas').getBoundingClientRect().height)])]))""")
                if shown["p1"] and len(shown["p2"]) == 3:
                    break
                time.sleep(0.5)
            assert [a for a, _, _ in shown["p1"]] == ["z"] and sorted(a for a, _, _ in shown["p2"]) == ["x", "y", "z"], shown
            w, ch = shown["p1"][0][1], shown["p1"][0][2]
            assert w > 400 and abs(ch - w * 48 / 64) < 4, shown                                       # the whole panel width, in the shape of the slice
            assert not errors, errors
    finally:
        stop(proc)
