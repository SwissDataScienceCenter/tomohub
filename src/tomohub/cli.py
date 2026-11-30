"""tomohub serve ...: the viewer (browser + MCP) in one process, started by the person in their own terminal (or by a RunAI launcher)."""
import argparse
import logging
import os
import threading

from .hub import Hub
from .workspace import DEFAULT_ROOT


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tomohub")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--workspace", default=DEFAULT_ROOT, help="root of the Workspaces (writable; large files belong on a big mount, not /myhome or /root)")
    s.add_argument("--root", action="append", default=[], help="allowed read root for data (repeatable)")
    s.add_argument("--scene", default=None, help="scene file (default <workspace>/scene.json)")
    s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8090); s.add_argument("--mcp-port", type=int, default=8775)
    s.add_argument("--base-path", default=None, help="also serve under this path prefix (default /$RUNAI_PROJECT/$RUNAI_JOB_NAME when set)")
    s.add_argument("--no-mcp", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, force=True)
    if os.path.realpath(a.workspace).startswith(("/root", "/tmp")) or os.stat(a.workspace if os.path.exists(a.workspace) else os.path.dirname(a.workspace.rstrip("/")) or "/").st_dev == os.stat("/").st_dev:
        print(f"WARNING: --workspace {a.workspace} is on the container's root filesystem; large files belong on a big mount (e.g. /mydata/sdate/shared/tomohub).", flush=True)
    hub = Hub(a.workspace, a.scene or os.path.join(a.workspace, "scene.json"), read_roots=a.root or ["/mydata", "/myhome/data", a.workspace])
    if not a.no_mcp:
        from .mcp_server import serve_mcp
        threading.Thread(target=serve_mcp, args=(hub, a.host, a.mcp_port), daemon=True).start()
    print(f"TomoHub: UI http://{a.host}:{a.port}/  MCP http://{a.host}:{a.mcp_port}/mcp  workspace {a.workspace}", flush=True)
    from .web import run
    run(hub, a.host, a.port, a.base_path)


if __name__ == "__main__":
    main()
