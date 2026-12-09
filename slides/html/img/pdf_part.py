"""Turn the pages of a beamer PDF into deck slides: one full-frame image per page, its web links kept clickable.

Run from this folder: python pdf_part.py <deck.pdf> <first>-<last> <part name>
Writes img/<part name>/pNN.webp and parts/<part name>.md. Consecutive pages with the same frame title
are the overlay steps of one beamer frame: they share a slide number.
"""
import sys
from pathlib import Path

import pymupdf
from PIL import Image

HERE = Path(__file__).parent
W, H = 980, 551  # deck size in CSS pixels

pdf, pages, name = sys.argv[1], sys.argv[2], sys.argv[3]
first, last = map(int, pages.split("-"))
out = HERE / name
out.mkdir(exist_ok=True)
doc = pymupdf.open(pdf)

slides, prev_title, frame = [], None, 0
for n in range(first, last + 1):
    page = doc[n - 1]
    pix = page.get_pixmap(matrix=pymupdf.Matrix(2 * W / page.rect.width, 2 * W / page.rect.width))
    Image.frombytes("RGB", (pix.width, pix.height), pix.samples).save(out / f"p{n:02d}.webp", quality=88)
    # The frame title sits in the top band; an untitled page is a frame of its own
    title = " ".join(" ".join(b[4].split()) for b in page.get_text("blocks") if b[1] < 45 and b[4].strip()) or f"untitled {n}"
    frame += title != prev_title
    prev_title = title
    sx, sy = W / page.rect.width, H / page.rect.height
    bg = "".join(f"{c:02x}" for c in pix.pixel(2, 2))  # the page colour fills any letterbox
    links = "".join(
        f'<a class="pdf-link" href="{link["uri"]}" target="_blank" style="left: {link["from"].x0 * sx:.0f}px; '
        f'top: {link["from"].y0 * sy:.0f}px; width: {link["from"].width * sx:.0f}px; height: {link["from"].height * sy:.0f}px"></a>'
        for link in page.get_links() if link["kind"] == pymupdf.LINK_URI)
    slides.append(f'<!-- .slide: class="pdf-page" data-frame="{name}-{frame}" data-background-image="img/{name}/p{n:02d}.webp" '
                  f'data-background-size="contain" data-background-color="#{bg}" data-transition="none" -->\n\n{links}')
(HERE.parent / "parts" / f"{name}.md").write_text("\n\n---\n\n".join(slides) + "\n")
print(name, len(slides), "pages,", frame, "frames")
