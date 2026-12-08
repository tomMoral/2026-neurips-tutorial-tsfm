"""PDF figures of the classification part (Ievgen's beamer) as SVG, with the crops the beamer applies."""
import re
from pathlib import Path
import pymupdf
SRC = Path(__file__).parents[3] / "fig/classification"
DST = Path(__file__).parent
# name -> (out name, trims in bp, in LaTeX order: left bottom right top)
CROPS = {
    "mantis-original-architecture": [("mantis-original-architecture", None), ("mantis-backbone", (512, 0, 0, 0))],
    "timee-original-architecture": [("timee-arch-top", (0, 0, 0, 164)), ("timee-arch-bottom", (0, 136, 0, 0))],
    "timee-original-generation": [("timee-generation-graphs", (0, 0, 125, 0)),
                                  ("timee-generation-shared", (245, 91, 7, 12)),
                                  ("timee-generation-signals", (238, 2, 0, 117))],
    "f654a640-1": [("har-data", None)],
}
for pdf in sorted(SRC.glob("*.pdf")):
    if pdf.stem == "har-tokenizer-resolved-pair":  # its frame is commented out
        continue
    for name, trim in CROPS.get(pdf.stem, [(pdf.stem, None)]):
        page = pymupdf.open(pdf)[0]
        if trim:
            # LaTeX trim is from the bottom-left; pymupdf rects are top-left origin
            r = page.rect
            l, b, rt, t = trim
            page.set_cropbox(pymupdf.Rect(l, t, r.x1 - rt, r.y1 - b))
        # Text as outlines: the figures keep the fonts and kerning of the PDF
        svg = page.get_svg_image(text_as_path=True)
        if name == "har-attention-query-routing":  # the query patch outline: thick and green over a white halo
            svg = re.sub(r'<path ([^>]*)stroke-width="2"([^>]*)stroke="#000000" (d="M[\d.]+ [\d.]+H[\d.]+V[\d.]+H[\d.]+V[\d.]+Z")/>',
                         r'<path \1stroke-width="7"\2stroke="#ffffff" \3/><path \1stroke-width="3.5"\2stroke="#12a150" \3/>', svg)
        svg = re.sub(r"font-family=\"DejaVu ?Sans[^\"]*\"", 'font-family="DejaVu Sans, Verdana, sans-serif"', svg)
        svg = svg.replace('font-family="Arial"', 'font-family="Arial, Liberation Sans, Helvetica, sans-serif"')
        (DST / f"{name}.svg").write_text(svg)
        print(name, len(svg) // 1024, "KB", sorted(set(re.findall(r'font-family="([^"]*)"', svg))))
