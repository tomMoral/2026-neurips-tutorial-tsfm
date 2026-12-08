"""The TSRadar plot: one axis per benchmark suite, one Bradley-Terry strength per model, shown family by family.

tsradar.csv comes from ~/workspace/results/jzay/radar_jzay.py (benchmark_tsfm full run on Jean Zay, 2026-12-07).
Run from this folder: python tsradar.py, writes tsradar.svg.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
INK, MUTED, RULE = "#24221d", "#716b5e", "#c4b89a"
strength = pd.read_csv(HERE / "tsradar.csv", index_col=0)
# Axis order around the circle, from the top left, clockwise
AXES = ["fev-bench SQL", "GIFT-Eval CRPS", "EEG balanced error", "UCR error rate"]
columns = [next(c for c in strength.columns if c.startswith(a)) for a in AXES]
# Area under the radar as a fraction of the full square: mean of r_i * r_(i+1) around the circle
aur = (strength[columns] * np.roll(strength[columns].to_numpy(), -1, axis=1)).mean(axis=1)
# (group id, heading, [(model, colour, dashed)])
GROUPS = [
    ("fc", "Forecasters", [("Timestral 209M", "#1f6f50", False), ("TimesFM 3", "#0b3d91", False), ("t0-gamma", "#8f2d56", False)]),
    ("cl", "Classifiers", [("TimEE", "#6250d6", False), ("Mantis", "#008300", False)]),
    ("eeg", "EEG models", [("REVE (EEG)", "#b5525a", True), ("CBraMod (EEG)", MUTED, True), ("EEGNet (EEG, from scratch)", INK, True)]),
    ("c3", "And then", [("Chronos-3", "#c05800", False)]),  # shown last, against the takeaway
]
CX, CY, R = 235, 240, 205
angles = np.deg2rad([135, 45, -45, -135])


def point(value, angle):
    return CX + R * value * np.cos(angle), CY - R * value * np.sin(angle)


out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="-80 20 1050 500" font-size="19">', '<g id="grid">']
for level in [.25, .5, .75, 1]:
    ring = " ".join(f"{x:.1f},{y:.1f}" for x, y in (point(level, a) for a in angles))
    style = f'stroke="{INK}" stroke-dasharray="5 4"' if level == .5 else f'stroke="{RULE}"'
    out.append(f'<polygon points="{ring}" fill="none" {style}/>')
for angle, column in zip(angles, columns):
    x, y = point(1, angle)
    out.append(f'<line x1="{CX}" y1="{CY}" x2="{x:.1f}" y2="{y:.1f}" stroke="{RULE}"/>')
    name, count = column.split(" (")
    anchor = "end" if np.cos(angle) < 0 else "start"
    dx, dy = (-8 if anchor == "end" else 8), (-26 if np.sin(angle) > 0 else 26)
    out.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}" fill="{INK}" font-weight="600">{name}</text>'
               f'<text x="{x + dx:.1f}" y="{y + dy + 20:.1f}" text-anchor="{anchor}" fill="{MUTED}" font-size="16">{count[:-1]}</text>')
out.append(f'<text x="{CX + R * .25 + 6}" y="{CY - R * .25 - 6}" fill="{INK}" font-size="14">0.5</text></g>')
legend_y = 60
for gid, heading, models in GROUPS:
    lines = []
    for k, (model, colour, dashed) in enumerate(models):
        v = strength.loc[model, columns].to_numpy()
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in (point(val, a) for val, a in zip(v, angles)))
        dash = ' stroke-dasharray="7 5"' if dashed else ""
        lines.append(f'<polygon points="{poly}" fill="none" stroke="{colour}" stroke-width="3.5"{dash}/>')
        lines += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{colour}" stroke="white" stroke-width="1.5"/>'
                  for x, y in (point(val, a) for val, a in zip(v, angles))]
        ly = legend_y + 30 + 26 * k
        lines.append(f'<line x1="600" y1="{ly - 5}" x2="636" y2="{ly - 5}" stroke="{colour}" stroke-width="3"{dash}/>'
                     f'<text x="646" y="{ly}" fill="{INK}">{model} <tspan fill="{MUTED}">{aur[model]:.2f}</tspan></text>')
    out.append(f'<g id="{gid}"><text x="600" y="{legend_y}" fill="{MUTED}" font-weight="600">{heading}</text>{"".join(lines)}</g>')
    legend_y += 40 + 26 * len(models)
out.append(f'<text x="600" y="{legend_y + 5}" fill="{MUTED}" font-size="15">Probability of beating an average model</text>'
           f'<text x="600" y="{legend_y + 24}" fill="{MUTED}" font-size="15">(Bradley-Terry). Centre: no result.</text>'
           f'<text x="600" y="{legend_y + 43}" fill="{MUTED}" font-size="15">Number: area under the radar (1 = full).</text>')
out.append("</svg>")
(HERE / "tsradar.svg").write_text("\n".join(out))
