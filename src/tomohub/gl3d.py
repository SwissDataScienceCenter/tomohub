"""The viewer's side of the 3D renderer: one persistent `python -m tomohub.render3d` process, asked for one picture at a time (a lock serialises requests), restarted when it
dies. A missing VTK or GL library comes back as a structured error with the install hint, not as a crash. TOMOHUB_3D_PYTHON names another interpreter for the worker
(one that has vtk or vtk-osmesa); the default is the viewer's own."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading

from .errors import TomoHubError

INSTALL_HINT = "pip install vtk (a GPU node with EGL) or pip install --extra-index-url https://wheels.vtk.org vtk-osmesa (CPU only), in the interpreter named by TOMOHUB_3D_PYTHON or the viewer's own"
TIMEOUT = 120.0


class Renderer:
    def __init__(self):
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.info: dict | None = None            # what `hello` said: window class, GL renderer string, VTK version
        self.error: str | None = None
        self.last_seconds: float | None = None

    def _start(self):
        py = os.environ.get("TOMOHUB_3D_PYTHON") or sys.executable
        self.proc = subprocess.Popen([py, "-m", "tomohub.render3d"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, start_new_session=True)
        self.info = None

    def _alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _ask(self, req: dict):
        data = (json.dumps(req) + "\n").encode()
        self.proc.stdin.write(data)
        self.proc.stdin.flush()
        head = self.proc.stdout.readline()
        if not head:
            raise EOFError("the 3D renderer exited (a missing library, or a crash in the GL driver)")
        h = json.loads(head)
        body = self.proc.stdout.read(h["n"]) if h["n"] else b""
        if not h["ok"]:
            raise RuntimeError(h["error"])
        return body, h["info"]

    def request(self, req: dict):
        """(png bytes or None, info). Raises TomoHubError render3d_unavailable / render3d_failed."""
        with self.lock:
            for attempt in (0, 1):
                if not self._alive():
                    self._start()
                try:
                    if self.info is None:
                        _, self.info = self._ask({"op": "hello"})
                    out = self._ask(req)
                    self.last_seconds = out[1].get("seconds")
                    return out
                except (EOFError, BrokenPipeError, OSError) as e:
                    self._kill()
                    if attempt:
                        self.error = str(e)
                        raise TomoHubError("render3d_unavailable", f"the 3D renderer could not start: {e}", "3d", INSTALL_HINT)
                except RuntimeError as e:
                    msg = str(e)
                    if "No module named" in msg and "vtk" in msg:
                        self.error = msg
                        raise TomoHubError("render3d_unavailable", "VTK is not installed for the 3D renderer", "3d", INSTALL_HINT)
                    raise TomoHubError("render3d_failed", msg, "3d", "see the viewer's log; the renderer stays up")

    def _kill(self):
        if self.proc is not None:
            try:
                self.proc.kill()
            except OSError:
                pass
        self.proc = None
        self.info = None

    def backend(self) -> dict:
        """What the worker reports (starts it if needed); {} when 3D is unavailable."""
        try:
            self.request({"op": "hello"})
        except TomoHubError:
            return {}
        return dict(self.info or {})

    def close(self):
        with self.lock:
            self._kill()
