"""Start `tomohub serve` here (GPU node), then use only MCP: reconstruct (GPU), pyramid, reproject, fourier, movie, snapshot of 2D and 3D panels."""
import asyncio, base64, json, os, shutil, subprocess, sys, time, urllib.request
from mcp import Client
from tomohub.hub import Hub
from tomohub.synthetic import make_phantom_scan

BASE = "/mydata/sdate/shared/tomohub/podtest"
shutil.rmtree(BASE, ignore_errors=True); os.makedirs(BASE)
spec, info = make_phantom_scan(f"{BASE}/data/ph", n_proj=720, shape=(48, 512), centre=255.4, stop=180.0, endpoint=False)
h = Hub(f"{BASE}/ws", f"{BASE}/scene.json", read_roots=[BASE]); h.open_scan("ph", spec=spec); h.apply({"sources": {"scan": {"workspace": "ph"}}})          # (the agent would open_scan a TIFF folder; a phantom has no log)
h.scan_edit({"rotation_centre": {"column": 255.4}}); del h
log = open(f"{BASE}/serve.log", "w")
srv = subprocess.Popen(["tomohub", "serve", "--workspace", f"{BASE}/ws", "--scene", f"{BASE}/scene.json", "--root", BASE, "--port", "8091", "--mcp-port", "8776"], stdout=log, stderr=subprocess.STDOUT)
for _ in range(60):
    try:
        urllib.request.urlopen("http://127.0.0.1:8091/state", timeout=2); break
    except Exception:
        time.sleep(1)

async def call(c, name, **a):
    r = await c.call_tool(name, a); t = next((b.text for b in r.content if b.type == "text"), "")
    return r.is_error, (json.loads(t) if t.startswith("{") and not r.is_error else t), [base64.b64decode(b.data) for b in r.content if b.type == "image"]

async def wait(c, jid, limit=900):
    t0 = time.time()
    while time.time() - t0 < limit:
        _, b, _ = await call(c, "jobs", action="poll", id=jid); st = b["result"]
        if st.get("state") in ("done", "failed", "cancelled", "interrupted"):
            print(f"  {jid}: {st['state']} in {time.time() - t0:.0f}s backend={st.get('backend')} {st.get('error') or ''}", flush=True); return st
        await asyncio.sleep(2)
    raise TimeoutError(jid)

async def main():
    ok = True
    async with Client("http://127.0.0.1:8776/mcp") as c:
        e, b, _ = await call(c, "apply", patch={"sources": {"scan": {"workspace": "ph"}}, "panels": {"new:a": {"type": "projection"}}}); assert not e, b
        e, b, _ = await call(c, "run_job", kind="reconstruct", params={"dry_run": True}); print("dry run:", json.dumps(b["result"])[:300], flush=True)
        e, b, _ = await call(c, "run_job", kind="reconstruct", params={"destripe": 0}); assert not e, b; rid = b["result"]["id"]; st = await wait(c, rid); ok &= st["state"] == "done"
        e, b, _ = await call(c, "apply", patch={"panels": {"new:v": {"type": "viewer", "params": {"recon": rid}}, "new:o": {"type": "ortho", "params": {"viewer": "p2"}}, "new:3": {"type": "volume3d", "params": {"recon": rid}}}}); assert not e, b
        for _ in range(60):                                                                  # the pyramid is built by a worker the viewer started
            _, b, _ = await call(c, "status")
            pyr = [r for r in b["status"]["reconstructions"] if r["id"] == rid]
            _, v, _ = await call(c, "describe", panel="p2")
            if "building" not in json.dumps(v):
                break
            await asyncio.sleep(2)
        for jk, params in (("reproject", {"recon": rid}), ("fourier", {"recon": rid})):
            e, b, _ = await call(c, "run_job", kind=jk, params=params); assert not e, b; st = await wait(c, b["result"]["id"]); ok &= st["state"] == "done"
        for pid in ("p1", "p2", "p3", "p4"):
            e, b, imgs = await call(c, "snapshot", panel=pid, width=400, height=300); print(f"  snapshot {pid}: {'ok' if not e and imgs else 'FAILED ' + str(b)[:200]}", flush=True); ok &= (not e and bool(imgs))
        e, b, _ = await call(c, "run_job", kind="movie", params={"panels": ["p3"], "sweep": {"kind": "turntable", "frames": 12}, "fps": 6, "size": [320, 240]}); assert not e, b
        st = await wait(c, b["result"]["id"]); ok &= st["state"] == "done"
        _, b, _ = await call(c, "status"); print("warnings:", b["status"]["warnings"], flush=True)
    return ok
ok = asyncio.run(main())
srv.terminate()
print("RESULT:", "ALL OK" if ok else "FAILURES", flush=True)
sys.exit(0 if ok else 1)
