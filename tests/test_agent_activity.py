"""The page says when the agent is working: a call that changes things covers the page (the person cannot edit meanwhile), a look shows a small notice, and it works while the
agent holds the hub lock."""
import asyncio
import os
import threading
import time

import numpy as np
import pytest

from tomohub import web
from tomohub.hub import Hub


def test_activity_is_reported_per_call_and_clears(tmp_path):
    h = Hub(str(tmp_path / "ws"), read_roots=[str(tmp_path)])
    assert h.agent_activity() == {"busy": False, "editing": False, "tool": None, "seconds": 0.0, "calls": 0}
    look = h.agent_begin("snapshot", False)
    a = h.agent_activity()
    assert a["busy"] and not a["editing"] and a["tool"] == "snapshot"
    edit = h.agent_begin("apply", True)
    a = h.agent_activity()
    assert a["busy"] and a["editing"] and a["tool"] == "apply" and a["calls"] == 2
    h.agent_end(edit)
    assert not h.agent_activity()["editing"] and h.agent_activity()["busy"]
    h.agent_end(look)
    assert not h.agent_activity()["busy"]


def test_mcp_tool_calls_are_tracked_even_when_they_fail(tmp_path):
    from tomohub import mcp_server
    h = Hub(str(tmp_path / "ws"), read_roots=[str(tmp_path)])
    seen = []
    orig = h.apply
    h.apply = lambda *a, **k: (seen.append(h.agent_activity()), orig(*a, **k))[1]
    tools = {t.name: t for t in asyncio.run(mcp_server.build(h).list_tools())}
    assert "apply" in tools
    srv = mcp_server.build(h)
    asyncio.run(srv.call_tool("apply", {"patch": {"global": {"mode": "counts"}}}))
    assert seen and seen[0]["editing"] and seen[0]["tool"] == "apply"
    assert not h.agent_activity()["busy"]
    with pytest.raises(Exception):
        asyncio.run(srv.call_tool("apply", {"patch": {"nonsense": 1}}))
    assert not h.agent_activity()["busy"]                                                      # a refused call does not leave the page covered


@pytest.fixture
def server(tmp_path):
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", "/myhome/tt_viewer/.browsers")
    from aiohttp import web as aw
    from test_e2e import free_port
    h = Hub(str(tmp_path / "ws"), read_roots=[str(tmp_path)])
    port, loop, ready = free_port(), asyncio.new_event_loop(), threading.Event()

    def run():
        asyncio.set_event_loop(loop)
        runner = aw.AppRunner(web.make_app(h))
        loop.run_until_complete(runner.setup())
        loop.run_until_complete(aw.TCPSite(runner, "127.0.0.1", port).start())
        ready.set()
        loop.run_forever()
    t = threading.Thread(target=run, daemon=True)
    t.start()
    assert ready.wait(10)
    yield h, port
    loop.call_soon_threadsafe(loop.stop)


def test_the_page_covers_itself_while_the_agent_edits_and_answers_while_the_hub_is_locked(server):
    from test_3d import pw
    h, port = server
    with pw.sync_playwright() as p:
        br = p.chromium.launch()
        pg = br.new_page(viewport={"width": 1100, "height": 700}); errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(f"http://127.0.0.1:{port}/")
        pg.wait_for_selector("#veil", state="attached")
        vis = lambda sel: pg.evaluate(f"getComputedStyle(document.querySelector('{sel}')).display")
        assert vis("#veil") == "none" and vis("#looking") == "none"
        tok = h.agent_begin("snapshot", False)
        pg.wait_for_function("getComputedStyle(document.querySelector('#looking')).display !== 'none'", timeout=5000)
        assert vis("#veil") == "none" and "taking a snapshot" in pg.inner_text("#looking")
        h.agent_end(tok)
        pg.wait_for_function("getComputedStyle(document.querySelector('#looking')).display === 'none'", timeout=5000)
        # an editing call: the page is covered although the hub lock is held for the whole call (state requests would block)
        tok = h.agent_begin("apply", True)
        done = threading.Event()
        threading.Thread(target=lambda: (h.lock.acquire(), done.wait(5), h.lock.release()), daemon=True).start()
        time.sleep(0.2)
        pg.wait_for_function("getComputedStyle(document.querySelector('#veil')).display === 'flex'", timeout=5000)
        txt = pg.inner_text("#veil")
        assert "The agent is editing the scene" in txt and "changing panels" in txt
        assert pg.evaluate("document.elementFromPoint(300, 300).closest('#veil') !== null")       # clicks hit the cover, not the panels behind it
        done.set()
        h.agent_end(tok)
        pg.wait_for_function("getComputedStyle(document.querySelector('#veil')).display === 'none'", timeout=5000)
        assert not errors, errors
