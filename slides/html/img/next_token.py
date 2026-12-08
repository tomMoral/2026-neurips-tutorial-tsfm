"""Next-token prediction in language and in forecasting: words, then daily patches of the Bd Sébastopol week.

Run from this folder: python next_token.py. Writes next_token.svg with groups `lang` and `ts` for @svg steps.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
PRIMARY, ACCENT, MUTED, INK, TINT, PAPER = "#1f6f50", "#a8680f", "#716b5e", "#24221d", "#e8e0cb", "#f5f0e4"
week = np.array(json.loads((HERE / "sebastopol_week.json").read_text())["week"])
W, GAP, X0 = 92, 10, 170


def box(x, y, fill, stroke="none", dash=""):
    return f'<rect x="{x}" y="{y}" width="{W}" height="56" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.6"{dash}/>'


def arrow(x1, x2, y):
    return f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{INK}" stroke-width="1.6" marker-end="url(#nt-ah)"/>'


def spark(x, y, values, colour, dash=""):
    v = (values - week.min()) / (week.max() - week.min())
    pts = " ".join(f"{x + 6 + (W - 12) * i / (len(v) - 1):.1f},{y + 50 - 44 * vi:.1f}" for i, vi in enumerate(v))
    return f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="2"{dash}/>'


def row(gid, y, label, cells, answer, caption):
    out = [f'<g id="{gid}">', f'<text x="20" y="{y + 34}" fill="{PRIMARY}" font-weight="600" font-size="21">{label}</text>']
    for k, cell in enumerate(cells):
        out += [box(X0 + k * (W + GAP), y, TINT), cell(X0 + k * (W + GAP), y)]
    xm = X0 + len(cells) * (W + GAP) + 10
    out += [arrow(xm - 8, xm + 30, y + 28),
            f'<rect x="{xm + 34}" y="{y + 6}" width="120" height="44" rx="6" fill="#dbe7df" stroke="{PRIMARY}"/>',
            f'<text x="{xm + 94}" y="{y + 34}" text-anchor="middle" fill="{PRIMARY}" font-weight="600" font-size="16">model</text>',
            arrow(xm + 154, xm + 192, y + 28), box(xm + 196, y, PAPER, ACCENT, ' stroke-dasharray="5 4"'), answer(xm + 196, y),
            f'<text x="{X0}" y="{y + 84}" fill="{MUTED}" font-size="16">{caption}</text>', "</g>"]
    return out


words = ["Paris", "counts", "its", "bikes", "every"]
text = lambda s: lambda x, y: f'<text x="{x + W / 2}" y="{y + 34}" text-anchor="middle" fill="{INK}" font-size="18">{s}</text>'
days = [week[24 * d:24 * (d + 1)] for d in range(6)]
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 260" font-size="17">',
       f'<defs><marker id="nt-ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker></defs>']
svg += row("lang", 10, "Language", [text(w) for w in words],
           lambda x, y: f'<text x="{x + W / 2}" y="{y + 34}" text-anchor="middle" fill="{ACCENT}" font-weight="600" font-size="18">hour</text>',
           "pretraining predicts the next word: a proxy for what users want")
svg += row("ts", 140, "Forecasting", [lambda x, y, d=d: spark(x, y, d, PRIMARY) for d in days[:5]],
           lambda x, y: spark(x, y, days[5], ACCENT, ' stroke-dasharray="4 3"'),
           "pretraining predicts the next values: exactly the forecast users want")
svg.append("</svg>")
(HERE / "next_token.svg").write_text("\n".join(svg))
