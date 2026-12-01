"""The agent's view of the same Scene the person sees. Tool results always start with the Status; images only come from `snapshot`."""
from __future__ import annotations

import json

import uvicorn
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from .errors import TomoHubError
from .scene import schema_text

INSTRUCTIONS = """\
You and the person look at the same Scene. Every response starts with the Status (scene state with each panel's parameters, the Scan summary,
running jobs, warnings). Images come only from `snapshot`, one panel at a time, small by default; use `probe` and `describe` for numbers instead.

Workflow: `open_scan(workspace, path)` proposes a scan.json for a TIFF folder from its beamline log (it lists its evidence; check it, then
`scan_edit({"confirmed": true})`). Then `apply({"sources": {"scan": {"workspace": NAME}}, "panels": {"new:a": {"type": "projection"}}})`.
Nothing is ever excluded or masked automatically: `analyze` only proposes (outlier frames, hot-pixel candidates). Decide with the person, then record it:
  scan_edit({"selection": [{"op": "drop", "indices": [17]}]})                        # take projection 17 out
  scan_edit({"selection": [{"op": "keep", "parity": "even"}]})                       # only even projections
  scan_edit({"selection": [{"op": "keep", "angle_window": [0, 90]}, {"op": "drop", "range": [10, 20]}]})
  scan_edit({"detector_mask": {"pixels": [[5, 7]], "regions": [[0, 10, 0, 4]]}})     # hot pixels / bad regions (median-filled)
Selection clauses: op keep|drop with exactly one of indices, range [start, stop(, step)], parity odd|even, every n, angle_window [lo, hi] degrees.
Selection and detector mask are replaced as a whole by each edit. Every edit is logged in scan.json and the previous version is kept.
Reconstruction-only work (no projections): `import_volume(workspace, path)` brings an existing volume (.npy, .h5, .tif, TIFF folder) in as Volume r<k> of a Workspace without projections;
viewer, ortho, volume3d, spectrum and slice_error panels, compare_recons / spectrum analyses, Fourier volumes and slice/turntable movies work on it. Projection, sinogram, frame_stats,
reproj and centre panels, reconstruct, reproject and the rotation centre need a Scan and answer `no_projections`.
Display modes (global.mode): counts, corrected = (p - dark) / (flat - dark), attenuation = -ln(corrected). A mode changes only what is drawn.
`apply` is an RFC 7396 merge-patch on the Scene (objects merge, null deletes, arrays replace); create panels with keys starting `new:`.
A bad patch changes nothing and returns {code, path, message, hint}. Arrays never travel through MCP: refer to data by path; inline plot data <= 5000 numbers.
Reading a sinogram row or frame statistics costs a read of every projection (cached afterwards); use projection_stride on a sinogram to make it cheaper.
Parameters:
""" + schema_text()


def build(hub) -> MCPServer:
    mcp = MCPServer("tomohub", instructions=INSTRUCTIONS)

    def text(o):
        return json.dumps(o, default=str)

    def guarded(fn, tool: str = "", edit: bool = False):
        """Runs one tool call. While it runs the page shows that the agent is working (`edit`: it changes things, so the page is also made read-only, like in the tt-viewer)."""
        token = hub.agent_begin(tool, edit) if tool else None
        try:
            return fn()
        except TomoHubError as e:
            raise ToolError(text(e.to_dict())) from e
        finally:
            if token is not None:
                hub.agent_end(token)

    def reply(result=None) -> str:
        return text({"status": hub.status(), "result": result})

    @mcp.tool()
    def status() -> str:
        """The Status: scene, panel arrangement and parameters, the Scan summary, jobs, warnings. No images."""
        return reply({})

    @mcp.tool()
    def list_data(path: str) -> str:
        """List a folder under the allowed roots (TIFF folders with their log, HDF5, npy) or describe a file; header information only."""
        return text({"listing": guarded(lambda: hub.guard.list(path), "list_data")})

    @mcp.tool()
    def open_scan(workspace: str, path: str | None = None, spec: dict | None = None) -> str:
        """Create or reopen the Workspace `workspace`. With `path` (a TIFF folder) a scan.json is proposed from its log, with the evidence; or pass a full `spec`."""
        return reply(guarded(lambda: hub.open_scan(workspace, path, spec), "open_scan", edit=True))

    @mcp.tool()
    def import_volume(workspace: str, path: str, dataset: str | None = None, link: bool = False, dry_run: bool = False) -> str:
        """Reconstruction-only work (there may be no projections): bring a volume you already have into Workspace `workspace` as an `imported` Volume r<k>, then show and compare it like any
        Reconstruction (viewer, ortho, volume3d, spectrum, slice_error panels; analyze compare_recons / spectrum; run_job fourier and movie). A new Workspace is created without projections; an
        existing one gets one more Volume. path: .npy (3D), .h5/.hdf5 (with `dataset`), a multi-page .tif/.tiff, or a folder of TIFF slices; axis 0 is the axial z; stored as float32. `link`: symlink
        a float32 C-order .npy instead of copying (the source must stay). The copy is a job: poll it with jobs(poll, id). dry_run states the size first. Then apply sources.scan = {workspace: ...}."""
        return reply(guarded(lambda: hub.import_volume(workspace, path, dataset, link, dry_run), "import_volume", edit=True))

    @mcp.tool()
    def scan_edit(patch: dict, note: str = "") -> str:
        """Merge-patch the Scan's analysis state: selection, detector_mask, angles, geometry, pixel_size_um, rotation_centre, notes, confirmed. Validated first; logged."""
        return reply(guarded(lambda: hub.scan_edit(patch, "agent", note), "scan_edit", edit=True))

    @mcp.tool()
    def apply(patch: dict, note: str = "") -> str:
        """Apply an RFC 7396 merge-patch to the Scene, atomically."""
        return reply(guarded(lambda: hub.apply(patch, "agent", note), "apply", edit=True))

    @mcp.tool()
    def snapshot(panel: str, width: int = 480, height: int = 360) -> list:
        """An image of one panel (default 480x360, max 1600) plus its parameters."""
        r, p = guarded(lambda: hub.snapshot(panel, width, height), "snapshot")
        return [reply({"panel": {"id": panel, "type": p["type"], "params": p["params"]}, "size": list(r.size)}), Image(data=r.png, format="png")]

    @mcp.tool()
    def probe(panel: str, target: dict) -> str:
        """Numbers at a place. projection panel: {"pixel": [row, col], "projection": optional} gives raw counts, dark, flat, corrected and attenuation;
        frame_stats / sinogram: {"projection": i} gives that frame's statistics."""
        return reply(guarded(lambda: hub.probe(panel, target), "probe"))

    @mcp.tool()
    def describe(panel: str) -> str:
        """Statistics of what a panel shows: range, percentiles, mask fraction, whether the current projection is in the Selection; frame_stats lists outlier frames (proposals)."""
        return reply(guarded(lambda: hub.describe(panel), "describe"))

    @mcp.tool()
    def analyze(what: str, key: str = "mean", k: float = 5.0, mode: str = "counts", params: dict | None = None) -> str:
        """Proposals that change nothing: what = outlier_frames (key: mean|p50|p95|p99|p999|max|max_over_p99, k robust sigmas), hot_pixels, flat_report,
        rotation_centre (params: method = mirror | sweep | com, plus the Centre panel's parameters: row, from_col, to_col, step, filter, pad_factor, metric, bin,
        max_views, destripe, rows), compare_recons (params {a: id, b: id}: RMS/mean difference, correlation, PSNR and the RMS per z slice of two Reconstructions on the same Grid), reprojection (params {recon, against, top}: the projection error of a finished re-projection, with the worst projections and rows; `against` adds a second Reconstruction and the RMS ratio - an independent check of the Rotation centre for 360 degree scans, not a held-out metric), spectrum (params {recons: [ids], against, slices, bins, align}: align removes the in-plane shift between each Reconstruction and `against` before the correlation, and the shift is reported; radial power spectrum per band, noise floor and the Fourier ring correlation of each Reconstruction with `against`, with the frequencies where it falls below 0.5 and 0.143 - agreement between Reconstructions, not a resolution against a truth). A sweep takes a while: the first call starts it and returns `computing`; call again with the same params. Commit a result with scan_edit."""
        return reply(guarded(lambda: hub.analyze(what, key=key, k=k, mode=mode, params=params), "analyze"))

    @mcp.tool()
    def run_job(kind: str, params: dict | None = None) -> str:
        """Start a job in a worker process and return at once. kind = reproject: forward-project a finished Reconstruction at every Projection's angle and compare with the
        measured attenuation; params {recon, views: all|used, store_fit, backend, dry_run, resume, force}; then use a `reproj` panel or analyze('reprojection'); NOT a held-out
        metric (the result says so) and the numpy reference is slow on big scans. kind = fourier: the centred 3D Fourier transform of a finished Reconstruction as a new Volume f<k> (params {recon, rows [r0, r1], crop [y0, y1, x0, x1], window hann|tukey|none, quantity log_amplitude|amplitude, backend, dry_run, force}; the estimate is stated by dry_run; view it in a `viewer` panel with recon f<k>: its Cursor is a frequency). kind = reconstruct; params = the Recipe (filter, pad_factor, destripe, rows [first, stop), bin, centre, dtype,
        backend) or {"resume": id} for an interrupted job; the Rotation centre defaults to the Scan's committed one. Add "dry_run": true to see the resolved Recipe and the
        cost (volume size, CPU seconds if it would run on the numpy reference) without starting; state a heavy job's size to the person before launching it."""
        return reply(guarded(lambda: hub.run_job(kind, params), "run_job", edit=True))

    @mcp.tool()
    def jobs(action: str = "list", id: str | None = None) -> str:
        """Reconstruction, re-projection and Fourier-volume jobs of the open Scan's Workspace: action = list | poll (id: state, rows done, seconds, meta, the log's tail if it failed) | cancel (id). A re-projection's id is 'reproj:<recon id>'."""
        return reply(guarded(lambda: hub.jobs_info(action, id), "jobs"))

    @mcp.tool()
    def reload_sources() -> str:
        """Forget cached Scans and derived data after files changed on disk."""
        return reply(guarded(hub.reload_sources, "reload_sources", edit=True))

    @mcp.tool()
    def undo(steps: int = 1) -> str:
        """Step back through the last 20 Scene versions (not Scan edits: those are in the Workspace's history/)."""
        return reply({"undone": guarded(lambda: hub.undo(steps), "undo", edit=True)})

    @mcp.tool()
    def history() -> str:
        """Scene versions that can still be undone, with author and note."""
        return reply({"history": hub.scene.history()})

    return mcp


def serve_mcp(hub, host="127.0.0.1", port=8775):
    asgi = build(hub).streamable_http_app(host=host)
    uvicorn.Server(uvicorn.Config(asgi, host=host, port=port, log_level="warning")).run()
