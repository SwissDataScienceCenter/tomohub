"""Fourier volumes and spectra (M5a): the half-spectrum transform against numpy's full fftn, the job end to end, refusals, the ring correlation on known signals,
the spectrum panel and the agent's numbers, and the Fourier volume in the browser's Slice viewer."""
import json
import time

import numpy as np
import pytest

from tomohub import fourier, recons
from tomohub.errors import TomoHubError
from tomohub.hub import Hub
from tomohub.synthetic import make_phantom_scan

DISKS = ((0.0, 0.0, 0.34, 0.020), (0.16, -0.10, 0.07, 0.060), (-0.14, 0.14, 0.05, 0.040))
W = 64


@pytest.mark.parametrize("shape", [(6, 20, 24), (5, 17, 21), (4, 16, 15)])
@pytest.mark.parametrize("window", ["hann", "none", "tukey"])
def test_the_half_spectrum_transform_equals_the_full_centred_fft(shape, window):
    rng = np.random.default_rng(1)
    v = rng.normal(size=shape).astype(np.float32) + 3.0
    w = [fourier.window_1d(n, window) for n in shape]
    full = np.fft.fftshift(np.fft.fftn(v * w[0][:, None, None] * w[1][None, :, None] * w[2][None, None, :]))
    amp = np.abs(full) / (w[0].sum() * w[1].sum() * w[2].sum())
    got = fourier.transform(v, window, "amplitude")
    assert got.shape == shape and np.allclose(got, amp, rtol=2e-4, atol=1e-6)
    z = fourier.frequency_info(shape)["zero_index"]
    assert np.isclose(got[tuple(z)], (v * w[0][:, None, None] * w[1][None, :, None] * w[2][None, None, :]).sum() / (w[0].sum() * w[1].sum() * w[2].sum()), rtol=1e-4)   # DC = windowed mean
    lg = fourier.transform(v, window, "log_amplitude")
    assert np.allclose(lg, np.log10(np.maximum(got, 1e-12)), atol=1e-5)


def test_a_cosine_peaks_at_its_frequency_with_the_cursor_convention():
    n = 32
    zz, yy, xx = np.mgrid[:n, :n, :n]
    v = np.cos(2 * np.pi * (3 * xx - 2 * yy) / n).astype(np.float32)           # frequency (fz, fy, fx) = (0, -2, 3) and its mirror
    a = fourier.transform(v, "none", "amplitude")
    z0 = fourier.frequency_info(v.shape)["zero_index"]
    peaks = {tuple(int(i) for i in np.argwhere(a > 0.2)[k]) for k in range(len(np.argwhere(a > 0.2)))}
    assert peaks == {(z0[0], z0[1] - 2, z0[2] + 3), (z0[0], z0[1] + 2, z0[2] - 3)}
    assert np.isclose(a[z0[0], z0[1] - 2, z0[2] + 3], 0.5, atol=1e-4)


def test_ring_correlation_is_one_for_equal_zero_for_independent_and_falls_with_noise():
    rng = np.random.default_rng(2)
    yy, xx = np.mgrid[:96, :96]
    base = np.sin(xx / 5.0) * np.cos(yy / 7.0) + 0.5 * np.sin((xx + yy) / 2.0)
    sl = [base + 0.1 * rng.normal(size=(96, 96)) for k in range(4)]                         # every ring carries some power
    assert np.allclose(fourier.ring_correlation(sl, sl)["correlation"], 1.0, atol=1e-6)
    n1 = [rng.normal(size=(96, 96)) for _ in range(8)]
    n2 = [rng.normal(size=(96, 96)) for _ in range(8)]
    c = fourier.ring_correlation(n1, n2)["correlation"]
    assert abs(c.mean()) < 0.1
    noisy = [b + 0.8 * rng.normal(size=(96, 96)) for b in sl[:1] * 6]
    cc = fourier.ring_correlation(sl[:1] * 6, noisy)
    f, c = cc["frequency"], cc["correlation"]
    assert c[: 10].mean() > 0.5 and c[-30:].mean() < 0.2                                   # signal at low frequencies, only noise above
    x = fourier.crossing(f, c, 0.5)
    assert x is not None and 0 < x < 0.3 and fourier.crossing(f, np.ones_like(c), 0.5) is None
    p = fourier.radial_spectrum([rng.normal(size=(96, 96)) for _ in range(6)])["power"]
    assert p[5:].std() / p[5:].mean() < 0.35                                               # white noise: a flat spectrum


@pytest.fixture
def hub(tmp_path):
    spec, info = make_phantom_scan(str(tmp_path / "ph"), n_proj=120, shape=(8, W), centre=31.4, disks=DISKS, stop=180.0, endpoint=False)
    h = Hub(workspace_root=str(tmp_path / "ws"), scene_path=str(tmp_path / "scene.json"), read_roots=[str(tmp_path)])
    h.open_scan("ph", spec=spec)
    h.apply({"sources": {"scan": {"workspace": "ph"}}})
    h.scan_edit({"rotation_centre": {"column": 31.4}})
    return h


def wait(h, jid, tries=900):
    for _ in range(tries):
        p = h.jobs_info("poll", jid)
        if p["state"] in ("done", "failed", "cancelled", "interrupted"):
            return p
        time.sleep(0.1)
    raise AssertionError(f"{jid} still {p['state']}")


def make_recon(h, **kw):
    rid = h.run_job("reconstruct", {"backend": "numpy", "destripe": 0, **kw})["id"]
    assert wait(h, rid)["state"] == "done"
    return rid


def test_the_fourier_job_writes_a_centred_volume_the_viewer_can_use(hub):
    rid = make_recon(hub)
    dry = hub.run_job("fourier", {"recon": rid, "dry_run": True})
    assert dry["dry_run"] and dry["estimate"]["peak_gb"] > 0 and dry["fourier"]["source"] == rid
    out = hub.run_job("fourier", {"recon": rid, "window": "hann"})
    fid = out["id"]
    assert fid == "f1" and wait(hub, fid)["state"] == "done"
    ws = hub.scan.workspace.root
    vol = np.load(f"{ws}/recons/{fid}/volume.npy")
    src = np.load(f"{ws}/recons/{rid}/volume.npy")
    assert vol.shape == src.shape and vol.dtype == np.float32
    np.testing.assert_allclose(vol, fourier.transform(src, "hann", "log_amplitude"), atol=1e-5)
    meta = json.load(open(f"{ws}/recons/{fid}/meta.json"))
    assert meta["fourier"]["source"] == rid and meta["fourier"]["zero_index"] == [s // 2 for s in src.shape] and meta["range"][0] < meta["range"][1]
    st = {r["id"]: r for r in hub.status()["reconstructions"]}
    assert st[fid]["kind"] == "fourier" and st[fid]["source"] == rid and st[rid]["kind"] == "reconstruct"
    assert [r["id"] for r in recons.finished(ws)] == [rid]                                   # the newest Reconstruction is never a Fourier volume
    for _ in range(100):                                                                      # the pyramid is built by the worker
        if hub.volume_meta(fid)["pyramid"]["state"] == "done":
            break
        time.sleep(0.1)
    vm = hub.volume_meta(fid)
    assert vm["recon"] == fid and vm["fourier"]["source"] == rid and vm["pyramid"]["state"] == "done"
    assert hub.volume_meta(None)["recon"] == rid
    t = hub.tile(fid, "z", src.shape[0] // 2, 0, 0, 0)
    assert t.shape[0] > 0 and t.dtype == np.uint16
    # the second Fourier volume gets its own id; a region and the amplitude quantity work
    f2 = hub.run_job("fourier", {"recon": rid, "rows": [2, 6], "crop": [8, 56, 8, 56], "quantity": "amplitude", "window": "none"})["id"]
    assert f2 == "f2" and wait(hub, f2)["state"] == "done"
    assert np.load(f"{ws}/recons/{f2}/volume.npy").shape == (4, 48, 48)


def test_the_fourier_job_refusals(hub):
    rid = make_recon(hub)
    for params, code in [({"recon": "r9"}, "no_recon"), ({"recon": rid, "rows": [0, 99]}, "bad_region"), ({"recon": rid, "crop": [0, 10, 0, 999]}, "bad_region"),
                         ({"recon": rid, "window": "boxcar"}, "bad_value"), ({"recon": rid, "quantity": "phase"}, "bad_value"), ({"recon": rid, "bogus": 1}, "unknown_parameter"),
                         ({"recon": rid, "backend": "torch"}, "no_gpu")]:
        with pytest.raises(TomoHubError) as e:
            hub.run_job("fourier", params)
        assert e.value.code == code, (params, e.value.code)
    old = fourier.CPU_MAX_GB
    fourier.CPU_MAX_GB = 1e-6
    try:
        with pytest.raises(TomoHubError) as e:
            hub.run_job("fourier", {"recon": rid})
        assert e.value.code == "too_heavy_for_cpu"
        assert wait(hub, hub.run_job("fourier", {"recon": rid, "force": True})["id"])["state"] == "done"
    finally:
        fourier.CPU_MAX_GB = old
    fid = "f1"
    for kind, params, code in [("reproject", {"recon": fid}, "not_a_reconstruction"), ("reconstruct", {"resume": fid}, "not_resumable")]:
        with pytest.raises(TomoHubError) as e:
            hub.run_job(kind, params)
        assert e.value.code == code, (kind, e.value.code)
    with pytest.raises(TomoHubError) as e:
        hub.run_job("fourier", {"recon": fid})                                                # a Fourier volume is not a Reconstruction to transform again
    assert e.value.code == "no_recon"


def test_spectrum_numbers_and_panel_compare_two_reconstructions(hub):
    a = make_recon(hub)
    b = make_recon(hub, centre=33.4)
    res = hub.analyze("spectrum", params={"recons": [a, b], "slices": 6, "bins": 48})
    ra, rb = res["recons"][a], res["recons"][b]
    assert res["against"] == a and "correlation" not in ra and rb["correlation"][0] > 0.9 and len(rb["correlation"]) <= 48
    assert rb["correlation_per_band"][0] > rb["correlation_per_band"][-1]                      # the two agree at low frequencies and less at high ones
    assert rb["frequency_where_correlation_below_0.5"] is None or 0 < rb["frequency_where_correlation_below_0.5"] <= 0.5
    assert len(ra["power_per_band"]) == 4 and ra["power_per_band"][0] > ra["noise_floor"] > 0
    assert np.isclose(ra["power_ratio_to_against"][0], 1.0)
    with pytest.raises(TomoHubError) as e:
        hub.analyze("spectrum", params={"recons": ["r9"]})
    assert e.value.code == "no_recon"
    with pytest.raises(TomoHubError) as e:
        hub.analyze("spectrum", params={"nope": 1})
    assert e.value.code == "unknown_parameter"
    hub.apply({"panels": {"new:s": {"type": "spectrum", "params": {"recons": [a, b], "slices": 4}}, "new:c": {"type": "spectrum", "params": {"show": "correlation", "slices": 4}}}})
    for pid in ("p1", "p2"):
        r = hub.render_panel(pid, 600, 400)
        assert r.png[:4] == b"\x89PNG"
    r = hub.render_panel("p2", 600, 400)
    assert len(r.png) > 5000                                                                    # a drawn curve, not the message
    only_one = hub.run_job("reconstruct", {"backend": "numpy", "destripe": 0, "rows": [0, 4]})["id"]
    wait(hub, only_one)
    with pytest.raises(TomoHubError) as e:
        hub.analyze("spectrum", params={"recons": [a, only_one]})
    assert e.value.code == "grid_mismatch"


pw = pytest.importorskip("playwright.sync_api")


@pytest.fixture
def fserver(tmp_path):
    import os
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", "/myhome/tt_viewer/.browsers")
    from test_e2e import free_port, http, start, stop
    spec, info = make_phantom_scan(str(tmp_path / "data" / "ph"), n_proj=60, shape=(4, 48), centre=23.4, disks=DISKS, stop=180.0, endpoint=False)
    ws, ui, mp = tmp_path / "ws", free_port(), free_port()
    h = Hub(str(ws), read_roots=[str(tmp_path)])
    h.open_scan("ph", spec=spec); h.apply({"sources": {"scan": {"workspace": "ph"}}}); h.scan_edit({"rotation_centre": {"column": 23.4}})
    rid = h.run_job("reconstruct", {"backend": "numpy", "destripe": 0})["id"]; wait(h, rid)
    fid = h.run_job("fourier", {"recon": rid})["id"]; wait(h, fid)
    for _ in range(100):
        if h.volume_meta(fid)["pyramid"]["state"] == "done":
            break
        time.sleep(0.1)
    proc = start(ws, tmp_path / "data", ui, mp, tmp_path / "s.log")
    http(ui, "apply", {"patch": {"sources": {"scan": {"workspace": "ph"}}, "panels": {"new:v": {"type": "viewer", "params": {"recon": fid}}, "new:s": {"type": "spectrum", "params": {"slices": 3}}}}})
    yield ui, fid
    stop(proc)


def test_the_viewer_shows_a_fourier_volume_with_frequency_coordinates_and_the_spectrum_panel_draws(fserver):
    ui, fid = fserver
    with pw.sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1400, "height": 1400}); errors = []
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None); pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(f"http://127.0.0.1:{ui}/")
        pg.wait_for_function("(() => { const i = document.querySelector('img[data-click=p2]'); return i && i.complete && i.naturalWidth > 0; })()", timeout=15000)
        pg.wait_for_function("document.querySelector('[data-vi=\"p1:z\"]') && /c\\/vox/.test(document.querySelector('[data-vi=\"p1:z\"]').textContent)", timeout=15000)
        label = pg.evaluate("document.querySelector('[data-vi=\"p1:x\"]').textContent")
        assert "+0 (+0.000 c/vox)" in label or "(+0.000 c/vox)" in label, label            # the cursor starts at the middle = zero frequency
        assert "Fourier of r1" in pg.evaluate("document.querySelector('[data-title=p1]').textContent")
        assert "power spectrum" in pg.evaluate("document.querySelector('[data-title=p2]').textContent")
        opts = pg.evaluate("[...document.querySelectorAll('[data-rec=p1] option')].map(o => o.value)")
        assert fid in opts
        assert not errors, errors
        b.close()
