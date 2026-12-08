"""Hand-drawn SVG versions of the TikZ diagrams of the classification part."""
from pathlib import Path
OUT = Path(__file__).parent
INK, MUTED, PRIMARY, ACCENT, RULE, CARD, TINT = "#24221d", "#716b5e", "#1f6f50", "#a8680f", "#c4b89a", "#fbf8f1", "#e1ece6"
HEAD = ('<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        'font-family="Source Sans 3, DejaVu Sans, sans-serif" text-anchor="middle">\n'
        '<defs><marker id="cl-ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
        '<path d="M0,0 L10,5 L0,10 z" fill="{m}"/></marker>'
        '<marker id="cl-ahp" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
        '<path d="M0,0 L10,5 L0,10 z" fill="{p}"/></marker></defs>\n')


def svg(name, w, h, body, defs=True):
    head = HEAD.format(w=w, h=h, m=MUTED, p=PRIMARY)
    if not defs:  # inlined by @svg: no marker ids that could clash in the page
        head = head[:head.index("<defs>")]
    (OUT / name).write_text(head + body + "</svg>\n")


def box(x, y, w, h, lines, hot=False, muted=False, size=14, bold=False, stroke=None):
    fill, st, col, sw = (TINT, PRIMARY, PRIMARY, 2.2) if hot else (CARD, stroke or RULE, MUTED if muted else INK, 1.5)
    weight = ' font-weight="bold"' if hot or bold else ""
    out = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{fill}" stroke="{st}" stroke-width="{sw}"/>\n'
    n = len(lines)
    for i, line in enumerate(lines):
        ty = y + h / 2 + (i - (n - 1) / 2) * size * 1.3 + size * .35
        out += f'<text x="{x + w / 2}" y="{ty:.1f}" font-size="{size}" fill="{col}"{weight}>{line}</text>\n'
    return out


def arrow(x1, y1, x2, y2, hot=False):
    c, m = (PRIMARY, "cl-ahp") if hot else (MUTED, "cl-ah")
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{2.2 if hot else 1.6}" marker-end="url(#{m})"/>\n'


# Roadmap: four numbered steps on a vertical line
body = f'<line x1="30" y1="30" x2="30" y2="270" stroke="{RULE}" stroke-width="2"/>\n'
for i, topic in enumerate(["Brief overview of classification TSFMs", "Embedding-based classification with Mantis",
                           "In-context learning with TimeEE", "Open challenges"]):
    y = 30 + 80 * i
    body += (f'<circle cx="30" cy="{y}" r="17" fill="{PRIMARY}"/><text x="30" y="{y + 6}" font-size="17" font-weight="bold" fill="white">{i + 1}</text>\n'
             f'<text x="65" y="{y + 8}" font-size="22" fill="{INK}" text-anchor="start">{topic}</text>\n')
svg("roadmap.svg", 620, 300, body)

# Mantis token generator unit, one branch highlighted
for hot in ["signal", "stats"]:
    body = box(10, 95, 140, 60, ["raw channel <tspan font-style='italic'>x</tspan>", "length <tspan font-style='italic'>T</tspan> = 128"])
    rows = {"signal": (15, "normalize <tspan font-style='italic'>x</tspan> → conv → norm → pool"),
            "diff": (95, "difference → normalize → conv → norm → pool"),
            "stats": (175, "raw patch means / stds → scalar encoders")}
    for k, (y, label) in rows.items():
        body += box(200, y, 390, 60, [label], hot=k == hot, muted=k != hot)
        body += arrow(150, 125, 198, y + 30, hot=k == hot) + arrow(590, y + 30, 638, 125, hot=k == hot)
    body += box(640, 95, 110, 60, ["join", "+ project"])
    svg(f"tokenizer-{hot}.svg", 760, 250, body)

# Mantis: held-out accuracy of each stage, one group of rows per step
rows = [("Raw samples", 49.58, "s1"), ("Signal branch only", 63.75, "s2"), ("Difference branch only", 62.92, "s2"),
        ("Statistics encodings only", 88.75, "s2"), ("Joined branches (before projection)", 89.58, "s3"),
        ("Projected tokens (no attention)", 93.75, "s4"), ("Best observed transformer block (4)", 95.83, "s5")]
x0, sx, y0, dy = 330, 4.2, 30, 40
body = ""
for t in [0, 25, 50, 75, 100]:
    x = x0 + t * sx
    body += f'<line x1="{x}" y1="10" x2="{x}" y2="{y0 + dy * 6 + 20}" stroke="#e5e0d5"/><text x="{x}" y="{y0 + dy * 6 + 42}" font-size="15" fill="{INK}">{t}</text>\n'
body += f'<line x1="{x0}" y1="{y0 + dy * 6 + 20}" x2="{x0 + 107 * sx}" y2="{y0 + dy * 6 + 20}" stroke="{MUTED}"/>\n'
body += f'<text x="{x0 + 50 * sx}" y="{y0 + dy * 6 + 70}" font-size="15" fill="{INK}">Held-out accuracy (%)</text>\n'
groups = {}
for i, (label, acc, g) in enumerate(rows):
    y, c = y0 + dy * i, "#8a8a8a" if g == "s1" else "#0072B2"
    groups.setdefault(g, "")
    groups[g] += (f'<text x="{x0 - 8}" y="{y + 5}" font-size="15" fill="{INK}" text-anchor="end">{label}</text>'
                  f'<line x1="{x0}" y1="{y}" x2="{x0 + acc * sx}" y2="{y}" stroke="{c}" stroke-opacity=".4" stroke-width="2.5"/>'
                  f'<circle cx="{x0 + acc * sx}" cy="{y}" r="5" fill="{c}"/>'
                  f'<text x="{x0 + acc * sx + 10}" y="{y + 5}" font-size="15" fill="{c}" text-anchor="start">{acc:.2f}%</text>\n')
for g, content in groups.items():
    body += f'<g id="mantis-{g}">\n{content}</g>\n'
svg("mantis-stages.svg", 820, 320, body, defs=False)

# In-context pretraining episode
it = lambda s, sub: f"<tspan font-style='italic'>{s}</tspan><tspan font-size='10' dy='4'>{sub}</tspan><tspan dy='-4'></tspan>"
body = box(10, 20, 200, 70, ["Synthetic task", "all labels known"])
body += box(260, 20, 250, 70, [f"Support <tspan font-style='italic'>S</tspan> = {{({it('x', 'i')}, {it('c', 'i')})}}", f"Query input: {it('x', 'q')} only"])
body += box(560, 20, 200, 70, ["TimeEE prediction", f"<tspan font-style='italic'>p̂</tspan><tspan font-size='10' dy='4'>θ</tspan><tspan dy='-4'>(</tspan>{it('c', 'q')} | <tspan font-style='italic'>S</tspan>, {it('x', 'q')})"], stroke=PRIMARY)
body += arrow(210, 55, 258, 55) + arrow(510, 55, 558, 55)
svg("icl-pretraining.svg", 770, 110, body)

# TimeEE backbone
body = ""
specs = [("Temporal attention", "5 layers", "within each recording", False), ("Cross-series attention", "5 layers", "same token position", True),
         ("Compression", "4 CLS slots", "to one 512D vector", False), ("ICL attention", "2 layers", "across recordings", True),
         ("Decoder", "6-class", "probabilities", False)]
for i, (a, b, c, hot) in enumerate(specs):
    x = 10 + i * 196
    body += box(x, 10, 170, 90, [a, b, c], size=13, stroke=PRIMARY if hot else None, bold=False)
    if i:
        body += arrow(x - 26, 55, x - 2, 55)
svg("timee-backbone.svg", 990, 110, body)

# CLIP-style zero-shot classification of a HAR series
wave = lambda y, c, a: (f'<path d="M30,{y} C55,{y - a} 75,{y + a} 100,{y} S145,{y - a} 170,{y} S205,{y + a} 230,{y}" '
                        f'fill="none" stroke="{c}" stroke-width="2.2"/>\n')
body = (f'<text x="130" y="22" font-size="15" font-weight="bold" fill="{INK}">HAR time series <tspan font-style="italic">x</tspan>(<tspan font-style="italic">t</tspan>)</text>\n'
        f'<rect x="20" y="32" width="220" height="110" rx="8" fill="none" stroke="{RULE}" stroke-width="1.5"/>\n'
        + wave(62, PRIMARY, 18) + wave(88, MUTED, -16) + wave(114, RULE, 12)
        + f'<rect x="20" y="190" width="220" height="64" rx="8" fill="none" stroke="{RULE}" stroke-width="1.5"/>\n'
        f'<text x="130" y="216" font-size="15" font-weight="bold" fill="{INK}">Class text</text>\n'
        f'<text x="130" y="240" font-size="13" fill="{INK}">“sitting”    “walking”</text>\n'
        + box(300, 47, 180, 80, ["<tspan font-weight='bold'>Time-series encoder</tspan>", "<tspan font-style='italic'>f</tspan><tspan font-size='10' dy='4'>TS</tspan>"])
        + box(300, 190, 180, 64, ["<tspan font-weight='bold'>Text encoder</tspan>", "<tspan font-style='italic'>f</tspan><tspan font-size='10' dy='4'>text</tspan>"])
        + arrow(240, 87, 298, 87, hot=True) + arrow(240, 222, 298, 222, hot=True)
        + f'<path d="M480,87 L540,155 M480,222 L540,155" stroke="{PRIMARY}" stroke-width="2.2" fill="none"/><circle cx="540" cy="155" r="4" fill="{PRIMARY}"/>\n'
        f'<line x1="540" y1="155" x2="572" y2="155" stroke="{PRIMARY}" stroke-width="2.2" marker-end="url(#cl-ahp)"/>\n'
        f'<text x="690" y="88" font-size="15" font-weight="bold" fill="{INK}">Class probabilities</text>\n'
        f'<text x="630" y="122" font-size="14" fill="{INK}">sitting</text><text x="750" y="122" font-size="14" fill="{INK}">walking</text>\n'
        f'<rect x="580" y="132" width="100" height="46" fill="none" stroke="{RULE}" stroke-width="1.5"/><text x="630" y="161" font-size="16" fill="{INK}">0.18</text>\n'
        f'<rect x="700" y="132" width="100" height="46" fill="{TINT}" stroke="{PRIMARY}" stroke-width="2.2"/><text x="750" y="161" font-size="16" font-weight="bold" fill="{INK}">0.82</text>\n')
svg("tsclip.svg", 820, 270, body)
