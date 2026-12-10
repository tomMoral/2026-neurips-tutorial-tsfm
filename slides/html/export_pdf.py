"""Export a reveal.js talk to PDF, one page per fragment step.

Usage: python export_pdf.py <out.pdf>
Serves this folder, then prints the deck with headless Chromium.
"""
import functools
import http.server
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

# The margaret copy, else Playwright's own browser (CI)
CHROMIUM = "/data/parietal/store3/work/thmoreau/claude-sandbox/workspace/tools/playwright/chromium_headless_shell-1248/chrome-headless-shell-linux64/chrome-headless-shell"

out = sys.argv[1]
root = Path(__file__).resolve().parent
handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=root)
server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{server.server_port}/index.html?print-pdf"

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=CHROMIUM if Path(CHROMIUM).exists() else None, args=["--disable-gpu", "--disable-dev-shm-usage"])
    page = browser.new_page()
    page.on("console", lambda m: m.type == "error" and print("console:", m.text))
    page.goto(url, wait_until="networkidle")
    page.wait_for_function("window.Reveal && Reveal.isReady()")
    page.evaluate("document.fonts.ready")
    page.wait_for_timeout(1500)
    page.pdf(path=out, prefer_css_page_size=True, print_background=True)
    browser.close()
server.shutdown()
print("exported", out)
