"""Shown through <img>, an SVG cannot use the fonts of the page: put the deck font in the file itself."""
import base64
import re
from pathlib import Path

FONTS = Path(__file__).parent.parent / "lib/vendor/fonts"
FACES = "".join(
    f'@font-face{{font-family:"Source Sans 3";font-weight:{w};font-style:{st};'
    f'src:url(data:font/woff2;base64,{base64.b64encode((FONTS / f"source-sans-3-latin-{w}-{st}.woff2").read_bytes()).decode()})}}'
    for w, st in [(400, "normal"), (400, "italic"), (600, "normal"), (700, "normal")])


def with_deck_font(svg):
    """The SVG text of a matplotlib figure, its text in Source Sans 3 embedded in the file."""
    svg = re.sub(r"font-family: [^;\"]*", "font-family: 'Source Sans 3', sans-serif", svg)
    return re.sub(r"(<svg[^>]*>)", rf"\1<style>{FACES}</style>", svg, count=1)
