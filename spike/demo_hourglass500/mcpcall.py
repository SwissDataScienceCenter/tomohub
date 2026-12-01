import sys, json, urllib.request
URL="http://127.0.0.1:8775/mcp"
H={"content-type":"application/json","accept":"application/json, text/event-stream"}
def post(body, sid=None):
    h=dict(H); 
    if sid: h["mcp-session-id"]=sid
    r=urllib.request.urlopen(urllib.request.Request(URL,json.dumps(body).encode(),h),timeout=120)
    t=r.read().decode(); return r.headers.get("mcp-session-id"), t
sid,_=post({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"op","version":"0"}}})
post({"jsonrpc":"2.0","method":"notifications/initialized"},sid)
tool=sys.argv[1]; args=json.load(open(sys.argv[2]))
_,t=post({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":tool,"arguments":args}},sid)
for line in t.splitlines():
    if line.startswith("data:"):
        d=json.loads(line[5:]); 
        for c in d.get("result",{}).get("content",[]):
            if c.get("type")=="text":
                try:
                    j=json.loads(c["text"]); j.pop("status",None); print(json.dumps(j,indent=1)[:3000])
                except Exception: print(c["text"][:3000])
            else: print(c.get("type"))
        if "error" in d: print(d["error"])
