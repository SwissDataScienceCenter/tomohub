#!/usr/bin/env python
"""M0 spike: serve windowed 8-bit slices of a volume pyramid and measure latency, newest-wins dropping and the link.

  python tile_server.py --vol DIR/vol.npy --levels-dir DIR --nlevels 4 --port 8090 [--host 0.0.0.0]

  GET /            page with 3 canvases + sliders (three Orthoslices), shows round-trip statistics
  GET /info        shapes of all levels and a default window
  GET /slice       ?level=&axis=&idx=&lo=&hi=&seq=[&delay_ms=]  -> raw uint8 (204 if a newer request for the axis arrived first)
  GET /bench       ?level=&axis=&idx=  -> server-side times for read / window / encode (raw, zlib, png); lets the agent test the link with curl
  POST /report     the page posts its latency statistics; appended to --log
"""
import argparse, asyncio, io, json, os, time, zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from aiohttp import web

RESIDENT_MAX_BYTES = 600 << 20  # levels up to this size are loaded into RAM at start-up

PAGE = """<!doctype html><meta charset=utf-8><title>TomoHub M0</title>
<style>body{font:14px sans-serif;margin:12px}canvas{width:380px;image-rendering:pixelated;background:#222}.v{display:inline-block;margin-right:12px}pre{background:#eee;padding:6px}</style>
<h3>TomoHub M0: tile latency</h3>
<div>scrub level <select id=sl></select> release level <select id=rl></select> <small>(levels 0 and 1 are read from the raw file: a cold y or x plane can take seconds to minutes; the page must stay usable meanwhile)</small><br> extra server delay (ms) <input id=dl value=0 size=4>
<button id=rep>post report</button> <button id=clr>clear stats</button></div>
<div id=views></div><pre id=stats></pre>
<script>
const info = await (await fetch('info')).json();
const L = info.levels.length;
for (const id of ['sl','rl']) { const s = document.getElementById(id); for (let i=0;i<L;i++) s.add(new Option('level '+i+' '+info.levels[i].join('x'), i)); }
document.getElementById('sl').value = Math.min(3, L-1); document.getElementById('rl').value = Math.min(2, L-1);
const lo = info.lo, hi = info.hi;
const st = {rtt:[], drop:0, abort:0, sent:0, done:0, rel:[]};
const cv = [], sl = [], seq=[0,0,0], ctl=[null,null,null];
const names = ['z (xy plane)','y (xz plane)','x (yz plane)'];
for (let a=0;a<3;a++) {
  const d = document.createElement('div'); d.className='v';
  const n0 = info.levels[0][a];
  d.innerHTML = `<div>${names[a]}</div><canvas id=c${a}></canvas><br><input type=range id=s${a} min=0 max=${n0-1} value=${n0>>1} style="width:380px">`;
  document.getElementById('views').appendChild(d);
}
async function draw(a, lvl, isRelease) {
  const idx0 = +document.getElementById('s'+a).value;
  const n0 = info.levels[0][a], nl = info.levels[lvl][a];
  const idx = Math.min(nl-1, Math.floor(idx0 * nl / n0));
  seq[a]++; const my = seq[a];
  if (ctl[a]) { ctl[a].abort(); st.abort++; }
  ctl[a] = new AbortController();
  const t0 = performance.now(); st.sent++;
  try {
    const r = await fetch(`slice?level=${lvl}&axis=${a}&idx=${idx}&lo=${lo}&hi=${hi}&seq=${my}&delay_ms=${document.getElementById('dl').value}`, {signal: ctl[a].signal});
    if (r.status === 204) { st.drop++; return; }
    const w = +r.headers.get('X-W'), h = +r.headers.get('X-H');
    const buf = new Uint8Array(await r.arrayBuffer());
    const c = document.getElementById('c'+a); c.width = w; c.height = h;
    const ctx = c.getContext('2d'); const im = ctx.createImageData(w, h);
    for (let i=0, j=0; i<buf.length; i++, j+=4) { const v = buf[i]; im.data[j]=v; im.data[j+1]=v; im.data[j+2]=v; im.data[j+3]=255; }
    ctx.putImageData(im, 0, 0);
    const dt = performance.now() - t0; st.done++; (isRelease ? st.rel : st.rtt).push(dt);
  } catch (e) { if (e.name !== 'AbortError') console.error(e); }
}
function q(v,p){ if(!v.length) return NaN; const s=[...v].sort((x,y)=>x-y); return s[Math.min(s.length-1, Math.floor(p*s.length))]; }
function show() {
  document.getElementById('stats').textContent =
   `scrub requests sent ${st.sent}, completed ${st.done}, dropped by server (stale) ${st.drop}, aborted by client ${st.abort}\\n`+
   `scrub round trip ms: median ${q(st.rtt,.5).toFixed(1)}  p95 ${q(st.rtt,.95).toFixed(1)}  (n=${st.rtt.length})\\n`+
   `release round trip ms: median ${q(st.rel,.5).toFixed(1)}  p95 ${q(st.rel,.95).toFixed(1)}  (n=${st.rel.length})`;
}
setInterval(show, 500);
for (let a=0;a<3;a++) {
  const s = document.getElementById('s'+a);
  s.addEventListener('input', () => draw(a, +document.getElementById('sl').value, false));
  s.addEventListener('change', () => draw(a, +document.getElementById('rl').value, true));
  draw(a, +document.getElementById('sl').value, false);
}
document.getElementById('clr').onclick = () => { st.rtt=[]; st.rel=[]; st.drop=st.abort=st.sent=st.done=0; };
document.getElementById('rep').onclick = () => fetch('report', {method:'POST', body: JSON.stringify({rtt:st.rtt, rel:st.rel, drop:st.drop, abort:st.abort, sent:st.sent, done:st.done, ua:navigator.userAgent})});
</script>"""


class Pyramid:
    def __init__(self, vol, levels_dir, nlevels):
        self.paths = [vol] + [os.path.join(levels_dir, f"level{i}.npy") for i in range(1, nlevels + 1)]
        self.paths = [p for p in self.paths if os.path.exists(p)]
        self.maps, self.resident = [], []
        for p in self.paths:
            m = np.load(p, mmap_mode="r")
            small = m.nbytes <= RESIDENT_MAX_BYTES and p != self.paths[0]
            if small:  # M0 finding: a cold strided read of even a 250 MB level takes seconds on NFS, so coarse levels live in RAM
                t0 = time.perf_counter(); m = np.array(m); print(f"loaded {p} into RAM in {time.perf_counter() - t0:.1f}s", flush=True)
            self.maps.append(m); self.resident.append(small)
        top = np.asarray(self.maps[-1])
        self.lo, self.hi = [float(v) for v in np.percentile(top, [1, 99.5])]

    def cut(self, level, axis, idx, stale=lambda: False, block=16):
        """One slice. Memory-mapped levels are read in blocks of `block` z-planes and `stale()` is checked between blocks,
        so a read nobody wants any more (the slider moved on) stops after a block instead of running for minutes. Returns None if stale."""
        m = self.maps[level]
        idx = int(np.clip(idx, 0, m.shape[axis] - 1))
        if axis == 0 or self.resident[level]:
            return np.array(m[idx] if axis == 0 else m[:, idx] if axis == 1 else m[:, :, idx])  # np.array, not asarray: force the read
        nz = m.shape[0]
        out = np.empty((nz, m.shape[2 if axis == 1 else 1]), dtype=m.dtype)
        for z0 in range(0, nz, block):
            if stale():
                return None
            z1 = min(nz, z0 + block)
            out[z0:z1] = m[z0:z1, idx] if axis == 1 else m[z0:z1, :, idx]
        return out

    @staticmethod
    def window(a, lo, hi):
        return np.clip((a - lo) * (255.0 / max(hi - lo, 1e-12)), 0, 255).astype(np.uint8)


def make_app(pyr, log_path):
    fast = ThreadPoolExecutor(max_workers=4)
    lanes = {a: ThreadPoolExecutor(max_workers=1) for a in (0, 1, 2)}  # slow (memory-mapped) reads: one lane per axis
    latest = {0: 0, 1: 0, 2: 0}
    stats = {"served": 0, "dropped": 0, "aborted_midread": 0}

    async def index(_):
        return web.Response(text=PAGE.replace("<script>", '<script type="module">'), content_type="text/html")

    async def info(_):
        return web.json_response({"levels": [list(m.shape) for m in pyr.maps], "lo": pyr.lo, "hi": pyr.hi})

    def work(level, axis, idx, lo, hi, seq, delay):
        if seq < latest[axis]:
            return None
        if delay:
            time.sleep(delay / 1000.0)  # stands in for a slow disk
            if seq < latest[axis]:
                return None
        t0 = time.perf_counter()
        a = pyr.cut(level, axis, idx, stale=lambda: seq < latest[axis])
        if a is None:
            stats["aborted_midread"] += 1
            return None
        t1 = time.perf_counter()
        u8 = pyr.window(a, lo, hi)
        return u8, (t1 - t0) * 1000, (time.perf_counter() - t1) * 1000

    async def slice_(r):
        q = r.query
        level, axis, idx = int(q["level"]), int(q["axis"]), int(q["idx"])
        lo, hi, seq = float(q["lo"]), float(q["hi"]), int(q["seq"])
        delay = float(q.get("delay_ms", 0))
        latest[axis] = max(latest[axis], seq)
        ex = fast if pyr.resident[level] else lanes[axis]
        res = await asyncio.get_running_loop().run_in_executor(ex, work, level, axis, idx, lo, hi, seq, delay)
        if res is None:
            stats["dropped"] += 1
            return web.Response(status=204)
        u8, read_ms, win_ms = res
        stats["served"] += 1
        return web.Response(body=u8.tobytes(), headers={"X-W": str(u8.shape[1]), "X-H": str(u8.shape[0]), "X-Read-Ms": f"{read_ms:.2f}", "X-Window-Ms": f"{win_ms:.2f}",
                                                        "Content-Type": "application/octet-stream", "Cache-Control": "no-store"})

    async def bench(r):
        return await asyncio.get_running_loop().run_in_executor(fast, bench_sync, r.query)

    def bench_sync(q):
        level, axis, idx = int(q.get("level", 0)), int(q.get("axis", 0)), int(q.get("idx", 0))
        t0 = time.perf_counter(); a = pyr.cut(level, axis, idx); t1 = time.perf_counter()
        u8 = pyr.window(a, pyr.lo, pyr.hi); t2 = time.perf_counter()
        raw = u8.tobytes(); t3 = time.perf_counter()
        z = zlib.compress(raw, 1); t4 = time.perf_counter()
        out = {"level": level, "axis": axis, "idx": idx, "shape": list(u8.shape), "read_ms": round((t1 - t0) * 1000, 2), "window_ms": round((t2 - t1) * 1000, 2),
               "raw_bytes": len(raw), "zlib1_ms": round((t4 - t3) * 1000, 2), "zlib1_bytes": len(z)}
        try:
            from PIL import Image
            b = io.BytesIO(); t5 = time.perf_counter(); Image.fromarray(u8).save(b, "PNG", compress_level=1)
            out["png1_ms"] = round((time.perf_counter() - t5) * 1000, 2); out["png1_bytes"] = b.tell()
        except Exception as e:
            out["png_error"] = str(e)
        return web.json_response(out)

    async def stats_(_):
        return web.json_response({**stats, "latest_seq": latest, "resident_levels": pyr.resident})

    async def report(r):
        body = await r.json()
        with open(log_path, "a") as f:
            f.write(json.dumps({"t": time.time(), **body}) + "\n")
        return web.json_response({"ok": True, "server": stats})

    app = web.Application()
    app.add_routes([web.get("/", index), web.get("/info", info), web.get("/slice", slice_), web.get("/bench", bench), web.post("/report", report), web.get("/stats", stats_)])
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vol", required=True)
    ap.add_argument("--levels-dir", required=True)
    ap.add_argument("--nlevels", type=int, default=4)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--log", default="tile_server_report.jsonl")
    a = ap.parse_args()
    pyr = Pyramid(a.vol, a.levels_dir, a.nlevels)
    print("levels:", [m.shape for m in pyr.maps], "window", pyr.lo, pyr.hi, flush=True)
    app = make_app(pyr, a.log)
    # M0 finding: RunAI's external URL does NOT strip its path prefix (/<project>/<workload>/...), so the app must also answer under it.
    proj, job = os.environ.get("RUNAI_PROJECT"), os.environ.get("RUNAI_JOB_NAME")
    if proj and job:
        base = f"/{proj}/{job}"
        app.add_subapp(base, make_app(pyr, a.log))
        print("also serving under", base + "/", flush=True)
    web.run_app(app, host=a.host, port=a.port, print=lambda *_: None)


if __name__ == "__main__":
    main()
