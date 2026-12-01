import json, urllib.request
URL="http://127.0.0.1:8775/mcp"
H={"content-type":"application/json","accept":"application/json, text/event-stream"}
def post(b,sid=None):
    h=dict(H)
    if sid: h["mcp-session-id"]=sid
    r=urllib.request.urlopen(urllib.request.Request(URL,json.dumps(b).encode(),h),timeout=60); return r.headers.get("mcp-session-id"), r.read().decode()
sid,_=post({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"op","version":"0"}}})
post({"jsonrpc":"2.0","method":"notifications/initialized"},sid)
_,t=post({"jsonrpc":"2.0","id":2,"method":"tools/list"},sid)
for l in t.splitlines():
    if l.startswith("data:"): print([x["name"] for x in json.loads(l[5:])["result"]["tools"]])
