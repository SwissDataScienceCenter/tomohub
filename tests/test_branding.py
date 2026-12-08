"""The header and footer branding: the logos are served (also under a RunAI path prefix, since the links are relative), packaged, and shown in both colour schemes."""
import asyncio
import os
import time

import pytest

from tomohub import __version__, web
from tomohub.hub import Hub

from test_agent_activity import server  # noqa: F401  (fixture: the web app in a thread)


def test_the_page_carries_the_branding_with_relative_links():
    page = web.PAGE
    assert "{{version}}" not in page and f"v{__version__}" in page
    for name in ("psi-dark.svg", "psi-white.svg", "sdsc-white.png"):
        assert f'"brand/{name}"' in page and os.path.getsize(web.BRAND[name]) > 1000
    assert 'src="/brand' not in page                                                       # an absolute link would break under /project/job/


def test_the_logos_are_served_and_drawn_and_the_footer_covers_nothing(server):
    from test_3d import pw
    from test_e2e import http
    h, port = server
    assert http(port, "brand/psi-dark.svg")[1]["Content-Type"].startswith("image/svg")
    with pytest.raises(Exception):
        http(port, "brand/page.html")                                                      # only the listed files
    with pw.sync_playwright() as p:
        br = p.chromium.launch()
        for scheme, logo in (("light", "psi-dark.svg"), ("dark", "psi-white.svg")):
            pg = br.new_page(viewport={"width": 1100, "height": 600}, color_scheme=scheme); errors = []
            pg.on("pageerror", lambda e: errors.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/")
            pg.wait_for_function("[...document.images].filter(i => i.closest('#brandbar, #brandfoot')).every(i => i.complete && i.naturalWidth > 0)", timeout=10000)
            assert pg.evaluate("document.querySelector('#brandbar img').currentSrc").endswith(logo)
            text = pg.inner_text("#brandbar") + pg.inner_text("#brandfoot")
            assert "TomoHub" in text and "developed by" in text and "Paul Scherrer Institut" in text
            foot = pg.evaluate("(() => { const r = document.querySelector('#brandfoot').getBoundingClientRect(); return [r.top, r.height, innerHeight]; })()")
            assert foot[1] == 40 and abs(foot[0] + foot[1] - foot[2]) < 1
            assert float(pg.evaluate("parseFloat(getComputedStyle(document.body).paddingBottom)")) >= foot[1]      # the end of the page can scroll clear of the footer
            assert not errors, errors
            pg.close()
