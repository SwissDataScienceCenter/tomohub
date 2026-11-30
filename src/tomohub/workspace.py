"""Workspace: the writable folder of one Scan's work. The measured data is never written to.

  <root>/<name>/scan.json    analysis state (source, angles, Detector mask, Selection, Rotation centre, notes)
                 scene.json   the Scene (panels, cursor)  -- from M1b on
                 cache/       small derived files (frame statistics, ...)
                 recons/ jobs/ recipes/   from M3 on
The default root is a default, not a rule (--workspace).
"""
import json
import os

DEFAULT_ROOT = os.environ.get("TOMOHUB_WORKSPACES", "/mydata/sdate/shared/tomohub/workspaces")


class Workspace:
    def __init__(self, name: str, root: str = None):
        self.root = os.path.join(root or DEFAULT_ROOT, name)
        self.cache = os.path.join(self.root, "cache")
        os.makedirs(self.cache, exist_ok=True)

    @property
    def scan_json(self) -> str:
        return os.path.join(self.root, "scan.json")

    def exists(self) -> bool:
        return os.path.exists(self.scan_json)

    def load_spec(self) -> dict:
        with open(self.scan_json) as f:
            return json.load(f)

    def save_spec(self, spec: dict) -> None:
        tmp = self.scan_json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(spec, f, indent=1)
        os.replace(tmp, self.scan_json)   # atomic, as the Scene is saved
