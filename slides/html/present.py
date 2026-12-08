#!/usr/bin/env python3
"""Serve this deck on localhost and open this deck in the browser; Ctrl-C stops the server.

The slides load their parts with fetch, which a file:// URL blocks, hence the local server.
In the deck: F for full screen, S for the speaker view, Esc for the overview.
"""
import functools
import http.server
import threading
import webbrowser
from pathlib import Path

DECK = Path(__file__).resolve().parent

server = http.server.ThreadingHTTPServer(
    ("127.0.0.1", 0), functools.partial(http.server.SimpleHTTPRequestHandler, directory=DECK))
url = f"http://127.0.0.1:{server.server_port}/"
print(f"Serving the deck at {url} (Ctrl-C to stop)")
threading.Timer(.5, webbrowser.open, [url]).start()
try:
    server.serve_forever()
except KeyboardInterrupt:
    server.shutdown()
