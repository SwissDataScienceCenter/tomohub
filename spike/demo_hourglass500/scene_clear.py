#!/usr/bin/env python3
"""Remove every panel from the live TomoHub scene (data, volumes and caches are untouched). Needs the UI port-forward on localhost:8090."""
import json
import urllib.request

import sys
URL = "http://localhost:%s" % (sys.argv[1] if len(sys.argv) > 1 else "8090")
s = json.load(urllib.request.urlopen(URL + "/state"))
ids = list(s["scene"]["panels"])
patch = {"patch": {"panels": {i: None for i in ids}, "global": {"cursor": None, "projection": 0}}, "note": "Demo reset: all panels removed"}
r = urllib.request.urlopen(urllib.request.Request(URL + "/apply", json.dumps(patch).encode(), {"content-type": "application/json"}))
print("removed", ids, r.read().decode())
