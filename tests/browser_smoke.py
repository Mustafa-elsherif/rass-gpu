"""Open the page on a phone and a desk screen with every outside request refused.

python tests/browser_smoke.py _site     # docs/site plus docs/results.json
"""

import os
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import sync_playwright


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def exercise(page, base, width):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("console", lambda m: m.type == "error" and errors.append(m.text))
    page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(base) else r.abort())
    page.set_default_timeout(20000)
    page.goto(base + "/", wait_until="networkidle")
    assert page.locator(".wall canvas").count() == 3
    assert page.inner_text("#arrived") == "100%"
    used = [float(b.inner_text()[:-1]) for b in page.locator(".wall .meta div:first-child b").all()]
    assert used[2] > used[1] > used[0]  # FGD packs more than best fit, which packs more than random
    page.fill("#at", "40")
    assert page.inner_text("#arrived") == "40%"
    assert page.locator(".tabs button").count() == 5
    page.locator(".tabs button").nth(4).click()
    assert "expects the default mix" in page.inner_text("#table")
    assert page.locator("#curve path.line").count() == 6
    assert "18." in page.inner_text("#finding")
    assert page.evaluate("document.fonts.check('800 40px Archivo')")
    assert page.evaluate("document.documentElement.scrollWidth") <= width
    assert not errors, errors


if __name__ == "__main__":
    site = Path(sys.argv[1] if len(sys.argv) > 1 else "_site").resolve()
    handler = partial(Quiet, directory=str(site))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as http:
        Thread(target=http.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{http.server_port}"
        with sync_playwright() as p:
            browser = p.chromium.launch(channel=os.getenv("BROWSER_CHANNEL") or None)
            for width, height in [(390, 844), (1280, 900)]:
                tab = browser.new_page(viewport={"width": width, "height": height})
                exercise(tab, base, width)
                print("Passed", width)
                tab.close()
            browser.close()
        http.shutdown()
