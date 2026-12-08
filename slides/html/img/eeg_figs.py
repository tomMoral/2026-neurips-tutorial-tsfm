"""SVG versions of the TikZ diagrams of the EEG part (Théo Gnassounou's beamer slides).

Run from this folder: python eeg_figs.py.
"""
import base64
from pathlib import Path

import numpy as np

INK, MUTED, PRIMARY, ACCENT, TINT, RULE, CARD = "#24221d", "#716b5e", "#1f6f50", "#a8680f", "#e8e0cb", "#c4b89a", "#fbf8f1"
HERE = Path(__file__).parent
HEAD = (f'<defs><marker id="eah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
        f'<path d="M0,0 L10,5 L0,10 z" fill="{ACCENT}"/></marker>'
        f'<marker id="eahp" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
        f'<path d="M0,0 L10,5 L0,10 z" fill="{PRIMARY}" fill-opacity=".6"/></marker></defs>')


def text(x, y, s, fill=INK, size=15, **kw):
    attrs = "".join(f' {k.replace("_", "-")}="{v}"' for k, v in kw.items())
    return f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}"{attrs}>{s}</text>'


def lines(x, y, rows, fill=INK, size=15, dy=18, **kw):
    return "".join(text(x, y + k * dy, r, fill, size, **kw) for k, r in enumerate(rows))


def box(x, y, w, h, fill=CARD, stroke=PRIMARY, sw=1.5):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def arrow(x1, y1, x2, y2, color=ACCENT):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="2" marker-end="url(#eah)"/>'


def trace(x0, y0, w, k, amp=9):
    xs = np.linspace(0, w, 70)
    ys = y0 + amp * np.sin(xs / w * 18 + k) + amp * .45 * np.sin(xs / w * 50 + 2 * k)
    return f'<path d="M' + " L".join(f"{x0 + x:.1f},{y:.1f}" for x, y in zip(xs, ys)) + f'" fill="none" stroke="{PRIMARY}" stroke-width="1.5"/>'


def cell(x, y, s=18, fill=TINT, stroke=PRIMARY, op=1):
    return f'<rect x="{x}" y="{y}" width="{s}" height="{s}" rx="2" fill="{fill}" fill-opacity="{op}" stroke="{stroke}" stroke-width="1"/>'


# Shown through <img>, an SVG cannot use the page fonts: the deck font goes inside each file
FONTS = HERE.parent / "lib/vendor/fonts"
FACES = "".join(
    f'@font-face{{font-family:"Source Sans 3";font-weight:{w};font-style:{st};'
    f'src:url(data:font/woff2;base64,{base64.b64encode((FONTS / f"source-sans-3-latin-{w}-{st}.woff2").read_bytes()).decode()})}}'
    for w, st in [(400, "normal"), (400, "italic"), (700, "normal")])
STYLE = f'<style>{FACES}svg{{font-family:"Source Sans 3",sans-serif}}</style>'


def save(name, w, h, body, y0=0):
    (HERE / name).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 {y0} {w} {h}" font-size="15">\n{STYLE}\n{HEAD}\n{body}\n</svg>\n')


# Protocol: EEG window, frozen FM, one token per electrode, linear probe, four tasks
s = text(30, 30, "EEG window", MUTED)
for k, name in enumerate(["Fz", "C3", "Cz", "C4"]):
    s += text(28, 72 + 36 * k, name, MUTED, 14, text_anchor="end") + trace(36, 67 + 36 * k, 150, k)
s += arrow(200, 120, 240, 120)
s += box(250, 70, 160, 100, "#dce8e1") + lines(330, 112, ["pretrained FM"], INK, 17, text_anchor="middle")
s += text(330, 140, "frozen", ACCENT, 15, text_anchor="middle", font_weight="700")
s += lines(330, 30, ["LaBraM, CBraMod,", "REVE"], MUTED, 14, text_anchor="middle")
s += arrow(420, 120, 460, 120)
s += "".join(cell(470, 66 + 30 * k, 22, "#dce8e1") for k in range(4))
s += lines(481, 30, ["one token", "per electrode"], MUTED, 14, text_anchor="middle") + text(481, 205, "mean over time", MUTED, 13, text_anchor="middle")
s += arrow(505, 120, 545, 120)
s += box(555, 70, 120, 100, "#f1e6d2", ACCENT) + lines(615, 115, ["linear", "probe"], INK, 17, text_anchor="middle")
s += lines(615, 30, ["only part", "trained"], MUTED, 14, text_anchor="middle")
for k, task in enumerate(["sleep staging", "motor imagery", "seizure detection", "age regression"]):
    y = 52 + 46 * k
    s += f'<line x1="675" y1="120" x2="730" y2="{y + 15}" stroke="{RULE}" stroke-width="1.2"/>'
    s += box(730, y, 170, 30, CARD, RULE, 1) + text(815, y + 20, task, INK, 15, text_anchor="middle")
save("eeg_protocol.svg", 920, 220, s)

# Timeline of EEG FMs (models above, independent benchmarks below), Jan 2024 to Jan 2027
X0, M = 110, 23
mx = lambda mo: X0 + mo * M
s = f'<rect x="{X0}" y="150" width="{36 * M}" height="16" fill="{TINT}"/>'
for y0, lab in [(0, "2024"), (12, "2025"), (24, "2026")]:
    s += f'<line x1="{mx(y0)}" y1="150" x2="{mx(y0)}" y2="166" stroke="{RULE}"/>' + text(mx(y0 + 6), 163, lab, MUTED, 14, text_anchor="middle", font_weight="700")
s += text(X0 - 10, 70, "models", PRIMARY, 15, text_anchor="end", font_style="italic") + text(X0 - 10, 250, "benchmarks", ACCENT, 15, text_anchor="end", font_style="italic")
models = [(4, 0, "LaBraM", "2.5k h"), (11, 0, "EEGPT", ""), (15, 0, "CBraMod", ""), (15, 1, "NeuroLM", "up to 25k h"),
          (23, 0, "CSBrain", ""), (23, 1, "LUNA", ""), (23, 2, "BrainOmni", ""), (23, 3, "REVE", "60k h"), (26, 0, "LuMamba", "")]
pos = {}
for mo, lvl, name, note in models:
    y = 136 - 26 * lvl
    if lvl == 0:
        s += f'<line x1="{mx(mo)}" y1="150" x2="{mx(mo)}" y2="140" stroke="{PRIMARY}" stroke-opacity=".5"/>'
    anchor = "start" if mo == 26 else "middle"
    s += text(mx(mo), y, name, PRIMARY, 15, text_anchor=anchor, font_weight="700")
    half = 0 if anchor == "start" else 4.4 * len(name)  # half the width of a 15 px bold name
    pos[name] = (mx(mo), y - 5, half)
    if note:
        s += text(mx(mo) + half + 6, y, note, MUTED, 12)
# Lineages: dashed arrows from a model to its successor
for a_, b_ in [("LaBraM", "NeuroLM"), ("CBraMod", "CSBrain"), ("LUNA", "LuMamba")]:
    (xa, ya, ha), (xb, yb, hb) = pos[a_], pos[b_]
    x1, x2 = xa + ha + 2, xb - hb - 4 if b_ != "LuMamba" else xb + 10
    y2 = yb if b_ != "LuMamba" else yb - 12
    s += (f'<path d="M{x1},{ya} Q{(x1 + x2) / 2},{min(ya, y2) - 14} {x2},{y2}" fill="none" stroke="{PRIMARY}" stroke-opacity=".6" '
          f'stroke-dasharray="4 3" marker-end="url(#eahp)"/>')
s += (f'<line x1="{mx(29)}" y1="62" x2="{mx(29) + 30}" y2="62" stroke="{PRIMARY}" stroke-opacity=".6" stroke-dasharray="4 3" marker-end="url(#eahp)"/>'
      + text(mx(29) + 38, 66, "lineage", PRIMARY, 13, font_style="italic"))
names = ""  # drawn after every line: a later line passes under an earlier name
for mo, d, name, anchor in [(19, 0, "EEG-FM-Bench", "end"), (23, 1, "EEG-Bench", "end"), (24, 2, "EEG-FM-Compass", "end"),
                            (28, 2, "NeuralBench", "start"), (29, 1, "OmniEEG-Bench", "start"), (32, 0, "OpenEEG-Bench", "start"),
                            (35, 3, "NeuroAtlas", "end")]:
    y = 190 + 26 * d
    s += f'<line x1="{mx(mo)}" y1="166" x2="{mx(mo)}" y2="{y + 4}" stroke="{ACCENT}" stroke-opacity=".5"/>'
    names += text(mx(mo) + (4 if anchor == "start" else -4), y + 4, name, ACCENT, 15, text_anchor=anchor, font_weight="700",
                  stroke="#f5f0e4", stroke_width=10, stroke_linejoin="round", paint_order="stroke")
s += names
save("eeg_timeline.svg", 980, 262, s, y0=36)

# The shared recipe: data, patch, mask, encode, reconstruct, evaluate
s = box(20, 60, 100, 90, CARD) + lines(70, 90, ["large", "corpora"], INK, 15, text_anchor="middle") + text(70, 135, "TUH", INK, 15, text_anchor="middle", font_weight="700")
s += arrow(125, 105, 155, 105)
for k in range(3):
    s += trace(165, 75 + 30 * k, 170, k, 7)
s += "".join(f'<line x1="{165 + 42.5 * t}" y1="55" x2="{165 + 42.5 * t}" y2="150" stroke="{RULE}" stroke-dasharray="4 3"/>' for t in range(5))
s += text(250, 45, "patches of ~1 s", MUTED, 14, text_anchor="middle")
hidden = {(0, 1), (1, 3), (2, 0), (2, 2)}
def grid(x0, mark):
    g = ""
    for c in range(3):
        for t in range(4):
            h = (c, t) in hidden
            g += cell(x0 + 26 * t, 70 + 26 * c, 20, ACCENT if h else "#dce8e1", ACCENT if h else PRIMARY, .45 if h else 1)
            if h and mark:
                g += text(x0 + 26 * t + 10, 70 + 26 * c + 15, "?", INK, 13, text_anchor="middle")
    return g
s += arrow(345, 105, 375, 105) + grid(385, False) + text(434, 45, "channel × second", MUTED, 14, text_anchor="middle")
s += arrow(495, 105, 525, 105) + box(535, 65, 120, 80, "#dce8e1") + text(595, 110, "transformer", INK, 16, text_anchor="middle") + text(595, 45, "any montage", MUTED, 14, text_anchor="middle")
s += arrow(665, 105, 695, 105) + grid(705, True) + text(754, 45, "predict hidden", MUTED, 14, text_anchor="middle")
s += arrow(815, 105, 845, 105) + box(855, 60, 110, 90, "#f1e6d2", ACCENT) + lines(910, 92, ["linear probe", "or", "fine-tune"], INK, 14, text_anchor="middle")
for x, lab in [(70, "0. data"), (250, "1. patch"), (434, "2. mask"), (595, "3. encode"), (754, "4. reconstruct"), (910, "5. evaluate")]:
    s += text(x, 185, lab, INK, 16, text_anchor="middle", font_weight="700")
save("eeg_recipe.svg", 980, 200, s)

# Handling any montage: four mechanisms on the same channel by time grid
mech = [("LaBraM", "ICLR 24", ["a learned vector", "per electrode name"]), ("CBraMod", "ICLR 25", ["a convolution over", "neighbouring rows"]),
        ("REVE", "NeurIPS 25", ["a Fourier code", "of (x, y, z, t)"]),
        ("BrainOmni", "NeurIPS 25", ["encodes position,", "orientation, type"])]
s = ""
for k, (name, venue, desc) in enumerate(mech):
    x0 = 70 + 240 * k
    s += text(x0 + 50, 24, name, PRIMARY, 17, text_anchor="middle", font_weight="700") + text(x0 + 50, 42, venue, MUTED, 12, text_anchor="middle")
    s += "".join(cell(x0 + 22 * t, 58 + 22 * c, 18, "#dce8e1") for c in range(3) for t in range(4))
    if k == 0:
        s += "".join(cell(x0 - 24, 58 + 22 * c, 16, ACCENT, ACCENT, .5) for c in range(3))
    elif k == 1:
        s += f'<rect x="{x0 - 3}" y="55" width="70" height="68" rx="4" fill="none" stroke="{ACCENT}" stroke-width="2"/>'
    elif k == 2:
        s += "".join(text(x0 - 4, 72 + 22 * c, "xyz", ACCENT, 11, text_anchor="end") for c in range(3))
    else:
        s += "".join(f'<circle cx="{x0 - 12}" cy="{67 + 22 * c}" r="6" fill="{ACCENT}" fill-opacity=".4" stroke="{ACCENT}"/>' for c in range(3))
    s += lines(x0 + 50, 150, desc, INK, 14, text_anchor="middle")
s += f'<line x1="20" y1="205" x2="960" y2="205" stroke="{RULE}" stroke-width="2"/>' + f'<path d="M960,199 L972,205 L960,211 z" fill="{RULE}"/>'
s += f'<rect x="330" y="194" width="320" height="22" fill="#f5f0e4"/>' + text(490, 210, "from a lookup table to a function of the sensor", MUTED, 14, text_anchor="middle")
save("eeg_montage.svg", 980, 225, s)

# Spatial and temporal attention: which tokens the black one attends to, rows are electrodes, columns are time
pats = [("Full", "LaBraM, REVE", lambda c, t: True), ("Criss-cross", "CBraMod", lambda c, t: c == 1 or t == 2),
        ("Sparse by region", "CSBrain", lambda c, t: (c, t) in [(1, 4), (2, 1)]), ("Space, then time", "EEGPT, LUNA", None)]
# CSBrain: 2 regions of 2 electrodes, 2 windows of 3 patches; the token sees the same position in the
# other window, and one electrode (the summary) of the other region
s = ""
for k, (name, who, on) in enumerate(pats):
    x0 = 40 + 240 * k
    s += text(x0 + 75, 22, name, PRIMARY, 17, text_anchor="middle", font_weight="700") + text(x0 + 75, 42, who, MUTED, 13, text_anchor="middle")
    for c in range(4):
        for t in range(6):
            me = (c, t) == ((1, 1) if who == "CSBrain" else (1, 2))
            lit = on is not None and on(c, t)
            s += cell(x0 + 26 * t, 56 + 26 * c, 22, INK if me else ("#9cc3b0" if lit else CARD), INK if me else PRIMARY)
    if who == "CSBrain":
        dash = f'stroke="{ACCENT}" stroke-width="2.2" stroke-dasharray="6 4"'
        s += f'<line x1="{x0 - 6}" y1="{56 + 26 * 2 - 2}" x2="{x0 + 26 * 6 + 2}" y2="{56 + 26 * 2 - 2}" {dash}/>'
        s += f'<line x1="{x0 + 26 * 3 - 2}" y1="50" x2="{x0 + 26 * 3 - 2}" y2="{56 + 26 * 4 + 2}" {dash}/>'
    if on is None:
        s += "".join(f'<line x1="{x0 + 26 * t + 11}" y1="160" x2="{x0 + 26 * t + 11}" y2="174" stroke="{ACCENT}" stroke-width="1.5" marker-end="url(#eah)"/>' for t in range(6))
        s += "".join(cell(x0 + 26 * t, 178, 22, ACCENT, ACCENT, .4) for t in range(6))
s += text(40, 196, "time →, rows = electrodes", MUTED, 13)
save("eeg_attention.svg", 980, 210, s)

# Model scaling: parameters (log, x) against pretraining hours (log, y), plus a row for no pretraining.
# Hours from slides/review/1-methods.md (CBraMod, CodeBrain: largest run of their scaling study).
# LaBraM sizes: Base 5.8M, Large 46M, Huge 369M (LaBraM paper). EEGPT is left out: hours not in the review.
DX, DY, XL, YB = 150, 70, 130, 218
lx = lambda e: XL + (e - 5) * DX
ly = lambda e: YB - 50 - (e - 3) * DY
NONE, AX = YB - 12, YB + 8
s = (f'<line x1="{XL}" y1="{AX}" x2="{lx(10) + 25}" y2="{AX}" stroke="{RULE}" stroke-width="2"/>'
     f'<line x1="{XL}" y1="{AX}" x2="{XL}" y2="{ly(5) - 20}" stroke="{RULE}" stroke-width="2"/>')
for e, lab in [(5, "100K"), (6, "1M"), (7, "10M"), (8, "100M"), (9, "1B"), (10, "10B")]:
    s += f'<line x1="{lx(e)}" y1="{AX - 5}" x2="{lx(e)}" y2="{AX + 5}" stroke="{RULE}"/>' + text(lx(e), AX + 22, lab, MUTED, 13, text_anchor="middle")
s += text(lx(10) + 32, AX + 5, "params", MUTED, 13)
for e, lab in [(3, "1k h"), (4, "10k h"), (5, "100k h")]:
    s += (f'<line x1="{XL - 5}" y1="{ly(e)}" x2="{XL + 5}" y2="{ly(e)}" stroke="{RULE}"/>'
          f'<line x1="{XL + 5}" y1="{ly(e)}" x2="{lx(10)}" y2="{ly(e)}" stroke="{RULE}" stroke-dasharray="2 4"/>'
          + text(XL - 10, ly(e) + 5, lab, ACCENT, 13, text_anchor="end"))
s += text(XL - 10, NONE + 5, "none", ACCENT, 13, text_anchor="end")
s += text(40, ly(4), "pretraining hours", ACCENT, 14, text_anchor="middle", transform=f"rotate(-90 40 {ly(4)})")
# LaBraM: three sizes on the same 2.5k h
y = ly(3.40)
s += f'<line x1="{lx(6.76)}" y1="{y}" x2="{lx(8.57)}" y2="{y}" stroke="{PRIMARY}" stroke-opacity=".6" stroke-width="2"/>'
s += "".join(f'<circle cx="{lx(x)}" cy="{y}" r="6" fill="{PRIMARY}"/>' for x in (6.76, 7.66, 8.57))
s += text(lx(7.66), y + 22, "LaBraM", PRIMARY, 15, text_anchor="middle", font_weight="700")
for e, h, name, dx, dy, anchor in [(6.69, 3.95, "CBraMod", -9, -8, "end"), (8.17, 3.95, "CodeBrain", 0, -12, "middle"),
                                   (7.84, 4.78, "REVE", -11, 5, "end"), (9.23, 4.40, "NeuroLM", 0, -12, "middle")]:
    s += f'<circle cx="{lx(e)}" cy="{ly(h)}" r="6" fill="{PRIMARY}"/>' + text(lx(e) + dx, ly(h) + dy, name, PRIMARY, 15, text_anchor=anchor, font_weight="700")
s += f'<circle cx="{lx(5.18)}" cy="{NONE}" r="6" fill="{ACCENT}"/>' + text(lx(5.18) + 11, NONE + 5, "CTNet", ACCENT, 15, font_weight="700")
save("eeg_scaling.svg", 980, 255, s)

# Open questions: what converged, what is open, and the question each open choice raises
s = (f'<defs><marker id="eor" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
     f'<path d="M0,0 L10,5 L0,10 z" fill="{RULE}"/></marker></defs>')
s += (text(135, 24, "converged", PRIMARY, 19, text_anchor="middle", font_weight="700") + text(445, 24, "open", ACCENT, 19, text_anchor="middle", font_weight="700")
      + text(800, 24, "what we test next", INK, 19, text_anchor="middle", font_weight="700"))
tick = lambda x, y: f'<path d="M{x},{y} l5,5 l10,-11" fill="none" stroke="{PRIMARY}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>'
for k, t in enumerate(["~1 s patches", "masked pretraining", "large corpora (TUH)", "any montage"]):
    y = 48 + 62 * k
    s += f'<rect x="30" y="{y}" width="210" height="36" rx="5" fill="#dce8e1" stroke="{PRIMARY}" stroke-opacity=".5"/>' + tick(44, y + 18) + text(70, y + 23, t, INK, 15)
open_y = []
for k, t in enumerate(["spatial encoding", "attention pattern", "evaluation protocol", "pretraining target", "scaling and data"]):
    y = 48 + 49 * k
    open_y.append(y + 17)
    s += f'<rect x="345" y="{y}" width="200" height="34" rx="5" fill="#f1e6d2" stroke="{ACCENT}" stroke-opacity=".7"/>' + text(361, y + 22, "?", ACCENT, 15, font_weight="700") + text(378, y + 22, t, INK, 15)
q_y = []
for k, t in enumerate(["Does the spatial mechanism help?", "Does aligning the data help?", "Which layer should we read?",
                       "How many labels are needed?", "Is an EEG FM better than a generic TSFM?"]):
    y = 44 + 50 * k
    q_y.append(y + 20)
    s += f'<rect x="650" y="{y}" width="300" height="40" rx="5" fill="{CARD}" stroke="{INK}" stroke-opacity=".4"/>' + text(800, y + 25, t, INK, 15, text_anchor="middle")
for a, b in [(0, 0), (1, 0), (2, 1), (2, 2), (2, 3), (3, 4), (4, 4)]:
    s += f'<line x1="547" y1="{open_y[a]}" x2="646" y2="{q_y[b]}" stroke="{RULE}" stroke-width="1.6" marker-end="url(#eor)"/>'
save("eeg_open.svg", 980, 300, s)

# EEGNet: EEG (electrodes x time) -> temporal filters -> spatial filter per band -> pooled features -> class
s = ""
s += text(85, 22, "EEG window", MUTED, 14, text_anchor="middle")
for k in range(4):
    s += trace(20, 48 + 26 * k, 130, k, amp=7)
s += text(85, 168, "electrodes × time", MUTED, 13, text_anchor="middle")
s += arrow(165, 90, 205, 90)
# temporal convolution: a few band-pass filters, each a stack of filtered copies
s += text(300, 22, "temporal conv", PRIMARY, 15, text_anchor="middle", font_weight="700")
for f, (freq, col) in enumerate([(10, PRIMARY), (22, ACCENT), (40, MUTED)]):
    x0, y0 = 220 + 12 * f, 40 + 12 * f
    s += f'<rect x="{x0}" y="{y0}" width="130" height="90" rx="4" fill="{CARD}" stroke="{col}" stroke-width="1.5"/>'
xs = np.linspace(0, 110, 80)
for k in range(4):
    y = 74 + 18 * k
    s += '<path d="M' + " L".join(f"{254 + x:.1f},{y + 6 * np.sin(x / 110 * 40 + k):.1f}" for x in xs) + f'" fill="none" stroke="{MUTED}" stroke-width="1.2"/>'
s += text(300, 168, "one band-pass filter per map", MUTED, 13, text_anchor="middle")
s += arrow(390, 90, 430, 90)
# spatial depthwise convolution: electrodes of each map summed into one row
s += text(520, 22, "spatial conv", PRIMARY, 15, text_anchor="middle", font_weight="700")
for k in range(4):
    s += cell(445, 46 + 24 * k, 18, TINT, PRIMARY)
    s += f'<line x1="465" y1="{55 + 24 * k}" x2="560" y2="91" stroke="{PRIMARY}" stroke-opacity=".5" stroke-width="1.3"/>'
s += f'<rect x="562" y="80" width="40" height="22" rx="3" fill="{PRIMARY}" fill-opacity=".25" stroke="{PRIMARY}"/>'
s += text(520, 168, "weights over electrodes, per filter", MUTED, 13, text_anchor="middle")
s += arrow(620, 90, 660, 90)
# separable conv + pooling
s += text(730, 22, "pool + conv", PRIMARY, 15, text_anchor="middle", font_weight="700")
for k in range(5):
    s += cell(672 + 24 * k, 80, 20, TINT, PRIMARY)
s += text(730, 168, "summarise over time", MUTED, 13, text_anchor="middle")
s += arrow(800, 90, 840, 90)
s += box(850, 66, 110, 48, f"{ACCENT}22", ACCENT)
s += text(905, 96, "class", INK, 15, text_anchor="middle", font_weight="700")
s += text(905, 168, "trained end to end", MUTED, 13, text_anchor="middle")
save("eeg_eegnet.svg", 980, 180, s)

# Band power: EEG window -> spectrum (Welch) -> mean log power in 5 bands -> features
s = ""
s += text(85, 22, "EEG window", MUTED, 14, text_anchor="middle")
for k in range(4):
    s += trace(20, 48 + 26 * k, 130, k + 3, amp=7)
s += text(85, 168, "each electrode", MUTED, 13, text_anchor="middle")
s += arrow(165, 90, 205, 90)
# spectrum with five shaded bands, log frequency axis
s += text(390, 22, "power spectrum (Welch)", PRIMARY, 15, text_anchor="middle", font_weight="700")
fx = lambda f: 225 + (np.log(f) - np.log(.5)) / (np.log(45) - np.log(.5)) * 330
bands = [("δ", .5, 4), ("θ", 4, 8), ("α", 8, 13), ("β", 13, 30), ("γ", 30, 45)]
for k, (name, lo, hi) in enumerate(bands):
    s += f'<rect x="{fx(lo):.1f}" y="40" width="{fx(hi) - fx(lo):.1f}" height="100" fill="{PRIMARY if k % 2 == 0 else ACCENT}" fill-opacity=".12"/>'
    s += text((fx(lo) + fx(hi)) / 2, 156, name, INK, 15, text_anchor="middle", font_weight="700")
f = np.geomspace(.5, 45, 120)
p = 58 + 72 * (np.log(f) - np.log(.5)) / (np.log(45) - np.log(.5)) - 22 * np.exp(-((f - 10.5) / 1.8) ** 2)
s += '<path d="M' + " L".join(f"{fx(a):.1f},{b:.1f}" for a, b in zip(f, p)) + f'" fill="none" stroke="{PRIMARY}" stroke-width="2"/>'
s += f'<line x1="{fx(.5)}" y1="140" x2="{fx(45)}" y2="140" stroke="{RULE}"/>'
s += text(390, 176, "frequency (Hz)", MUTED, 13, text_anchor="middle")
s += arrow(575, 90, 615, 90)
# five log powers per electrode
s += text(700, 22, "log power per band", PRIMARY, 15, text_anchor="middle", font_weight="700")
for k, (h, (name, _, _)) in enumerate(zip([62, 44, 52, 30, 18], bands)):
    x = 640 + 26 * k
    s += f'<rect x="{x}" y="{130 - h}" width="20" height="{h}" rx="2" fill="{PRIMARY if k % 2 == 0 else ACCENT}" fill-opacity=".7"/>'
    s += text(x + 10, 156, name, INK, 15, text_anchor="middle", font_weight="700")
s += arrow(780, 90, 820, 90)
s += box(830, 58, 130, 64, f"{ACCENT}22", ACCENT)
s += text(895, 85, "kNN (seizures)", INK, 14, text_anchor="middle")
s += text(895, 107, "ridge (age)", INK, 14, text_anchor="middle")
s += text(895, 168, "nothing learned", MUTED, 13, text_anchor="middle")
save("eeg_bandpower.svg", 980, 185, s)

# Euclidean alignment: the covariances of each subject, before and after whitening by the subject's mean covariance
BLUE = "#3b6fa8"
SUBJ = [PRIMARY, ACCENT, BLUE]


def ellipse(cx, cy, rx, ry, angle, color, op=.18):
    return (f'<ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" transform="rotate({angle:.0f} {cx:.1f} {cy:.1f})" '
            f'fill="{color}" fill-opacity="{op}" stroke="{color}" stroke-width="1.4"/>')


rng = np.random.default_rng(1)
s = text(190, 22, "one covariance per trial", PRIMARY, 15, text_anchor="middle", font_weight="700")
for k, (cx, cy, ang, rx, ry) in enumerate([(85, 95, 20, 34, 14), (190, 70, 70, 30, 12), (295, 110, -35, 40, 16)]):
    for _ in range(4):
        s += ellipse(cx + rng.normal(0, 6), cy + rng.normal(0, 6), rx * rng.uniform(.85, 1.15), ry * rng.uniform(.85, 1.15),
                     ang + rng.normal(0, 8), SUBJ[k])
    s += text(cx, cy + 58, f"subject {k + 1}", SUBJ[k], 13, text_anchor="middle", font_weight="700")
s += text(475, 22, "Motor imagery: Euclidean alignment", ACCENT, 16, text_anchor="middle", font_weight="700")
s += arrow(395, 95, 555, 95)
s += text(475, 80, "whiten each subject", INK, 14, text_anchor="middle")
s += text(475, 122, "by its mean covariance", MUTED, 13, text_anchor="middle")
s += text(475, 140, "no label needed", ACCENT, 13, text_anchor="middle", font_weight="700")
s += text(760, 22, "same reference for every subject", PRIMARY, 15, text_anchor="middle", font_weight="700")
for k in range(3):
    for _ in range(4):
        s += ellipse(760 + rng.normal(0, 7), 95 + rng.normal(0, 7), 30 * rng.uniform(.85, 1.15), 26 * rng.uniform(.85, 1.15),
                     rng.uniform(0, 180), SUBJ[k], .1)
s += f'<circle cx="760" cy="95" r="28" fill="none" stroke="{INK}" stroke-width="1.6" stroke-dasharray="5 4"/>'
s += text(830, 160, "mean = identity", INK, 13, text_anchor="middle")
save("eeg_align_ea.svg", 980, 175, s)

# CMMN: the spectrum of each night, mapped by a filter onto the mean spectrum of the training subjects
fx = lambda f: (np.log(f) - np.log(.5)) / (np.log(45) - np.log(.5))
f = np.geomspace(.5, 45, 100)
base = lambda shift, tilt, peak: 48 + 50 * fx(f) * tilt + shift - peak * np.exp(-((f - 12.5) / 1.5) ** 2)
curves = [base(0, 1.0, 9), base(-10, .85, 13), base(10, 1.15, 4)]
bary = base(0, 1.0, 9)


def spectra(x0, ys, w=300):
    return "".join('<path d="M' + " L".join(f"{x0 + w * fx(a):.1f},{b:.1f}" for a, b in zip(f, y)) +
                   f'" fill="none" stroke="{SUBJ[k]}" stroke-width="2"/>' for k, y in enumerate(ys))


s = text(190, 22, "one spectrum per night", PRIMARY, 15, text_anchor="middle", font_weight="700")
s += spectra(40, curves)
s += f'<line x1="40" y1="115" x2="340" y2="115" stroke="{RULE}"/>' + text(190, 131, "frequency", MUTED, 13, text_anchor="middle")
s += text(475, 22, "Sleep: CMMN", ACCENT, 16, text_anchor="middle", font_weight="700")
s += arrow(395, 70, 555, 70)
s += text(475, 58, "one filter per subject", INK, 14, text_anchor="middle")
s += text(475, 92, "to the mean spectrum", MUTED, 13, text_anchor="middle")
s += text(475, 109, "no label needed", ACCENT, 13, text_anchor="middle", font_weight="700")
s += text(760, 22, "same spectrum for every night", PRIMARY, 15, text_anchor="middle", font_weight="700")
s += spectra(610, [bary + d for d in (-1.5, 0, 1.5)])
s += '<path d="M' + " L".join(f"{610 + 300 * fx(a):.1f},{b:.1f}" for a, b in zip(f, bary)) + f'" fill="none" stroke="{INK}" stroke-width="1.6" stroke-dasharray="5 4"/>'
s += f'<line x1="610" y1="115" x2="910" y2="115" stroke="{RULE}"/>' + text(760, 131, "frequency", MUTED, 13, text_anchor="middle")
save("eeg_align_cmmn.svg", 980, 140, s)

# Which layer to probe: a linear probe on the features after each block, the block chosen on the training subjects
s = text(70, 30, "EEG window", MUTED, 14, text_anchor="middle")
for k in range(3):
    s += trace(15, 55 + 18 * k, 110, k, amp=5)
s += arrow(132, 72, 160, 72)
names = ["input", "block 1", "block 2", "block 3", "…", "block L"]
xb = [170 + 92 * k for k in range(len(names))]
s += f'<rect x="{xb[0] - 8}" y="38" width="{xb[-1] + 78 - xb[0] + 16}" height="68" rx="8" fill="{PRIMARY}" fill-opacity=".06" stroke="{PRIMARY}" stroke-dasharray="5 4"/>'
s += text((xb[0] + xb[-1] + 70) / 2, 28, "frozen foundation model", PRIMARY, 15, text_anchor="middle", font_weight="700")
best = 2
for k, (x, n) in enumerate(zip(xb, names)):
    if n == "…":
        s += text(x + 35, 78, "…", MUTED, 22, text_anchor="middle")
        continue
    s += box(x, 50, 70, 44, "#dce8e1" if k else CARD, PRIMARY) + text(x + 35, 77, n, INK, 14, text_anchor="middle")
    if k < len(names) - 1:
        s += f'<line x1="{x + 70}" y1="72" x2="{x + 92}" y2="72" stroke="{PRIMARY}" stroke-width="1.5"/>'
    hot = k == best
    s += f'<line x1="{x + 35}" y1="94" x2="{x + 35}" y2="128" stroke="{ACCENT}" stroke-width="1.5" stroke-dasharray="4 3" marker-end="url(#eah)"/>'
    s += (f'<rect x="{x + 7}" y="132" width="56" height="28" rx="5" fill="{ACCENT if hot else CARD}" fill-opacity="{.35 if hot else 1}" '
          f'stroke="{ACCENT}" stroke-width="{2.2 if hot else 1.2}"/>' + text(x + 35, 151, "probe", INK, 13, text_anchor="middle"))
s += text(xb[best] + 44, 181, "★ best on training subjects", ACCENT, 13, font_weight="700")
s += text(xb[-1] + 35, 181, "default: last block", MUTED, 13, text_anchor="middle")
# the chosen block, then a single test score
s += (f'<path d="M{xb[best] + 35},160 V206 H{xb[-1] + 193} V180" fill="none" stroke="{ACCENT}" stroke-width="2" '
      f'marker-end="url(#eah)"/>')
s += box(xb[-1] + 118, 118, 150, 56, f"{ACCENT}22", ACCENT)
s += text(xb[-1] + 193, 141, "score once on", INK, 14, text_anchor="middle") + text(xb[-1] + 193, 160, "test subjects", INK, 14, text_anchor="middle", font_weight="700")
save("eeg_layers.svg", 980, 215, s)

# Open challenge 1: simulate EEG. Ingredients -> sources in a head -> projected on any montage -> synthetic EEG -> pretrain
s = text(95, 24, "ingredients", PRIMARY, 16, text_anchor="middle", font_weight="700")
xs = np.linspace(0, 120, 90)
icons = [("rhythms", lambda x: 10 * np.sin(x / 120 * 6 * 2 * np.pi)),
         ("1/f background", lambda x: 14 - 26 * (1 - np.exp(-x / 25))),
         ("spindles, seizures", lambda x: 12 * np.exp(-((x - 60) / 18) ** 2) * np.sin(x / 120 * 14 * 2 * np.pi)),
         ("artefacts", lambda x: np.where(abs(x - 70) < 6, -14 + 2.3 * abs(x - 70), 0) + 2 * np.sin(x / 7))]
for k, (name, fn) in enumerate(icons):
    y = 58 + 48 * k
    s += '<path d="M' + " L".join(f"{35 + x:.1f},{y + v:.1f}" for x, v in zip(xs, fn(xs))) + f'" fill="none" stroke="{ACCENT}" stroke-width="1.8"/>'
    s += text(95, y + 26, name, MUTED, 12, text_anchor="middle")
s += arrow(180, 135, 220, 135)
# head with a few sources
s += text(320, 24, "sources in a head", PRIMARY, 16, text_anchor="middle", font_weight="700")
s += f'<circle cx="320" cy="135" r="80" fill="{CARD}" stroke="{RULE}" stroke-width="2"/>'
s += f'<path d="M308,56 L320,40 L332,56" fill="none" stroke="{RULE}" stroke-width="2"/>'
for cx, cy, ang in [(290, 110, 30), (345, 150, -60), (315, 180, 90), (350, 100, 160)]:
    dx, dy = 16 * np.cos(np.radians(ang)), 16 * np.sin(np.radians(ang))
    s += f'<circle cx="{cx}" cy="{cy}" r="5" fill="{ACCENT}"/>'
    s += f'<line x1="{cx}" y1="{cy}" x2="{cx + dx:.1f}" y2="{cy + dy:.1f}" stroke="{ACCENT}" stroke-width="2.2" marker-end="url(#eah)"/>'
s += arrow(412, 135, 455, 135)
s += text(434, 118, "head", MUTED, 12, text_anchor="middle") + text(434, 158, "model", MUTED, 12, text_anchor="middle")
# any montage: two scalps with different electrode sets
s += text(560, 24, "any montage", PRIMARY, 16, text_anchor="middle", font_weight="700")
few = [(0, 0), (-20, -14), (20, -14), (-20, 14), (20, 14)]
many = [(r * np.cos(a), r * np.sin(a)) for r, n in [(0, 1), (15, 6), (30, 12)] for a in np.linspace(0, 2 * np.pi, n, endpoint=False)]
for cy, pts in [(85, few), (185, many)]:
    s += f'<circle cx="560" cy="{cy}" r="42" fill="{CARD}" stroke="{RULE}" stroke-width="1.6"/>'
    for dx, dy in pts:
        s += f'<circle cx="{560 + dx:.1f}" cy="{cy + dy:.1f}" r="3.2" fill="{PRIMARY}"/>'
s += arrow(615, 135, 655, 135)
# synthetic EEG
s += text(735, 24, "synthetic EEG", PRIMARY, 16, text_anchor="middle", font_weight="700")
for k in range(6):
    s += trace(670, 60 + 30 * k, 130, k + 1, amp=6)
s += text(735, 248, "with labels for free", ACCENT, 13, text_anchor="middle", font_weight="700")
s += arrow(815, 135, 855, 135)
s += box(862, 108, 105, 54, f"{PRIMARY}22", PRIMARY) + text(914, 132, "pretrain", INK, 15, text_anchor="middle", font_weight="700") + text(914, 151, "an EEG FM", INK, 14, text_anchor="middle")
save("eeg_challenge_sim.svg", 980, 260, s)

# Open challenge 2: from reconstruction to discrimination
s = ""
# today: masked reconstruction
s += text(240, 24, "today: reconstruct", MUTED, 17, text_anchor="middle", font_weight="700")
for c in range(3):
    for t in range(5):
        hid = (c, t) in [(0, 1), (1, 3), (2, 0), (2, 2)]
        s += cell(40 + 26 * t, 56 + 26 * c, 22, ACCENT if hid else TINT, ACCENT if hid else PRIMARY, .45 if hid else 1)
        if hid:
            s += text(51 + 26 * t, 72 + 26 * c, "?", INK, 13, text_anchor="middle", font_weight="700")
s += arrow(178, 95, 210, 95)
s += box(216, 70, 110, 50, "#dce8e1", PRIMARY) + text(271, 100, "transformer", INK, 14, text_anchor="middle")
s += arrow(332, 95, 364, 95)
s += text(410, 90, "fill in the", INK, 14, text_anchor="middle") + text(410, 108, "hidden patches", INK, 14, text_anchor="middle")
s += text(240, 160, "borrowed from vision", MUTED, 13, text_anchor="middle")
# divider
s += f'<line x1="490" y1="30" x2="490" y2="175" stroke="{RULE}" stroke-width="1.5" stroke-dasharray="5 5"/>'
s += arrow(478, 95, 528, 95, ACCENT)
# challenge: discriminate, as classification FMs do
s += text(740, 24, "challenge: discriminate", ACCENT, 17, text_anchor="middle", font_weight="700")
for k, col in enumerate([PRIMARY, PRIMARY, ACCENT]):
    s += trace(545, 60 + 28 * k, 90, k, amp=5).replace(f'stroke="{PRIMARY}"', f'stroke="{col}"')
s += text(590, 150, "a few labelled", MUTED, 12, text_anchor="middle") + text(590, 165, "windows + a query", MUTED, 12, text_anchor="middle")
s += arrow(645, 95, 677, 95)
s += box(683, 70, 120, 50, f"{ACCENT}22", ACCENT) + text(743, 92, "classification", INK, 14, text_anchor="middle") + text(743, 110, "FM", INK, 14, text_anchor="middle")
s += arrow(809, 95, 841, 95)
for k, lab in enumerate(["sleep stage", "left / right", "seizure"]):
    s += f'<rect x="848" y="{58 + 27 * k}" width="112" height="22" rx="4" fill="{CARD}" stroke="{ACCENT}"/>' + text(904, 74 + 27 * k, lab, INK, 13, text_anchor="middle")
s += text(743, 142, "contrastive (Mantis)", MUTED, 12, text_anchor="middle") + text(743, 158, "in-context (TimeEE)", MUTED, 12, text_anchor="middle")
save("eeg_challenge_design.svg", 980, 180, s)

# Pretraining objectives: the same masked token, four targets
s = ""
for c in range(3):
    for t in range(5):
        me = (c, t) == (1, 2)
        s += cell(330 + 26 * t, 22 + 26 * c, 22, ACCENT if me else TINT, ACCENT if me else PRIMARY, .5 if me else 1)
s += text(341 + 52, 61, "?", INK, 14, text_anchor="middle", font_weight="700")
s += text(315, 52, "masked patch", MUTED, 13, text_anchor="end")
s += arrow(465, 61, 500, 61)
s += box(506, 38, 120, 46, "#dce8e1", PRIMARY) + text(566, 66, "transformer", INK, 14, text_anchor="middle")
s += text(650, 66, "predicts the hidden patch as…", MUTED, 13)
cols = [("raw waveform", "CBraMod, REVE, LUNA"), ("a discrete code (VQ)", "LaBraM, NeuroLM, BrainOmni"),
        ("band power", "SpecBraM (preprint)"), ("a latent (JEPA-like)", "EEGPT")]
for k, (name, who) in enumerate(cols):
    x0 = 20 + 240 * k
    s += f'<path d="M566,86 C566,110 {x0 + 110},104 {x0 + 110},124" fill="none" stroke="{RULE}" stroke-width="1.6" marker-end="url(#eor)"/>'
    s += f'<rect x="{x0}" y="128" width="220" height="150" rx="6" fill="{CARD}" stroke="{PRIMARY}" stroke-opacity=".5"/>'
    s += text(x0 + 110, 152, name, PRIMARY, 15, text_anchor="middle", font_weight="700")
    s += text(x0 + 110, 268, who, MUTED, 12, text_anchor="middle")
# 1. raw waveform: the samples, MSE
x0 = 20
s += trace(x0 + 30, 200, 160, 1, amp=14).replace(f'stroke="{PRIMARY}"', f'stroke="{ACCENT}"')
s += text(x0 + 110, 245, "mean squared error", INK, 13, text_anchor="middle")
# 2. discrete code: a codebook, one entry chosen
x0 = 260
for i in range(8):
    hot = i == 5
    s += f'<rect x="{x0 + 22 + 22 * i}" y="182" width="18" height="30" rx="2" fill="{ACCENT if hot else TINT}" fill-opacity="{.6 if hot else 1}" stroke="{ACCENT if hot else PRIMARY}"/>'
s += text(x0 + 22 + 22 * 5 + 9, 177, "#6", ACCENT, 12, text_anchor="middle", font_weight="700")
s += text(x0 + 110, 245, "classify among K codes", INK, 13, text_anchor="middle")
# 3. band power: five bars
x0 = 500
for i, (h, b) in enumerate(zip([44, 30, 36, 20, 12], "δθαβγ")):
    s += f'<rect x="{x0 + 50 + 26 * i}" y="{212 - h}" width="20" height="{h}" rx="2" fill="{PRIMARY if i % 2 == 0 else ACCENT}" fill-opacity=".7"/>'
    s += text(x0 + 60 + 26 * i, 227, b, INK, 12, text_anchor="middle", font_weight="700")
s += text(x0 + 110, 245, "power per frequency band", INK, 13, text_anchor="middle")
# 4. latent: a second encoder (slow copy) embeds the full input
x0 = 740
s += box(x0 + 20, 172, 80, 40, "#dce8e1", PRIMARY) + text(x0 + 60, 190, "slow", INK, 12, text_anchor="middle") + text(x0 + 60, 205, "copy", INK, 12, text_anchor="middle")
s += arrow(x0 + 104, 192, x0 + 130, 192)
for i in range(4):
    s += f'<rect x="{x0 + 136 + 15 * i}" y="182" width="12" height="20" rx="2" fill="{ACCENT}" fill-opacity="{.3 + .15 * i}" stroke="{ACCENT}"/>'
s += text(x0 + 110, 245, "predict its embedding", INK, 13, text_anchor="middle")
s = (f'<defs><marker id="eor" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
     f'<path d="M0,0 L10,5 L0,10 z" fill="{RULE}"/></marker></defs>') + s
save("eeg_objectives.svg", 980, 290, s)

# Masking geometry (Guetschel et al.): a mask is a region of the head and a stretch of time
s = text(150, 24, "space: a disc of radius r", PRIMARY, 16, text_anchor="middle", font_weight="700")
s += f'<circle cx="150" cy="140" r="95" fill="{CARD}" stroke="{RULE}" stroke-width="2"/>'
s += f'<path d="M136,47 L150,30 L164,47" fill="none" stroke="{RULE}" stroke-width="2"/>'
mc, mr = (178, 118), 46
s += f'<circle cx="{mc[0]}" cy="{mc[1]}" r="{mr}" fill="{ACCENT}" fill-opacity=".18" stroke="{ACCENT}" stroke-width="1.8" stroke-dasharray="5 4"/>'
for gx in range(-3, 4):
    for gy in range(-3, 4):
        x, y = 150 + 26 * gx, 140 + 26 * gy
        if (x - 150) ** 2 + (y - 140) ** 2 > 82 ** 2:
            continue
        hid = (x - mc[0]) ** 2 + (y - mc[1]) ** 2 < mr ** 2
        s += f'<circle cx="{x}" cy="{y}" r="5" fill="{ACCENT if hid else PRIMARY}"/>'
s += f'<line x1="{mc[0]}" y1="{mc[1]}" x2="{mc[0] + mr}" y2="{mc[1]}" stroke="{ACCENT}" stroke-width="2"/>'
s += text(mc[0] + mr / 2, mc[1] - 6, "r", ACCENT, 15, text_anchor="middle", font_weight="700")
# time
s += text(450, 24, "time: a block of length L", PRIMARY, 16, text_anchor="middle", font_weight="700")
s += f'<rect x="440" y="50" width="70" height="180" fill="{ACCENT}" fill-opacity=".18" stroke="{ACCENT}" stroke-width="1.8" stroke-dasharray="5 4"/>'
for k in range(6):
    s += trace(330, 66 + 30 * k, 240, k, amp=6).replace(f'stroke="{PRIMARY}"', f'stroke="{ACCENT if 1 <= k <= 3 else PRIMARY}"')
s += f'<line x1="440" y1="244" x2="510" y2="244" stroke="{ACCENT}" stroke-width="2"/>' + text(475, 262, "L", ACCENT, 15, text_anchor="middle", font_weight="700")
# the trade-off, as a schematic
s += text(790, 24, "the size of the mask matters", PRIMARY, 16, text_anchor="middle", font_weight="700")
x0, x1, yb = 640, 940, 220
s += f'<line x1="{x0}" y1="{yb}" x2="{x1}" y2="{yb}" stroke="{RULE}" stroke-width="2" marker-end="url(#eah)"/>'
xs = np.linspace(0, 1, 80)
ys = yb - 25 - 120 * np.exp(-((xs - .45) / .22) ** 2)
s += '<path d="M' + " L".join(f"{x0 + 10 + 280 * a:.1f},{b:.1f}" for a, b in zip(xs, ys)) + f'" fill="none" stroke="{PRIMARY}" stroke-width="2.4"/>'
px = x0 + 10 + 280 * .45
s += f'<circle cx="{px:.1f}" cy="{yb - 145}" r="6" fill="{ACCENT}"/>' + text(px, yb - 157, "best: L ≈ 2 s, r ≈ 9 cm", ACCENT, 14, text_anchor="middle", font_weight="700")
s += text(x0, yb + 20, "too small:", INK, 13) + text(x0, yb + 36, "neighbours give it away", MUTED, 12)
s += text(x1, yb + 20, "too large:", INK, 13, text_anchor="end") + text(x1, yb + 36, "nothing to infer from", MUTED, 12, text_anchor="end")
s += text(x1 + 8, yb + 5, "mask size", MUTED, 12)
s += text(x0 - 6, yb - 80, "downstream", MUTED, 13, text_anchor="middle", transform=f"rotate(-90 {x0 - 6} {yb - 80})")
save("eeg_masking.svg", 1000, 270, s)

# Reproducible: pretrained EEG FMs from the Hugging Face Hub, through braindecode, into notebook 03
s = ""
for k, name in enumerate(["LaBraM", "CBraMod", "REVE", "…"]):
    y = 20 + 44 * k
    s += box(20, y, 150, 34, CARD, PRIMARY) + text(95, y + 23, name, INK, 15, text_anchor="middle", font_weight="700" if name != "…" else "400")
    s += f'<line x1="172" y1="{y + 17}" x2="238" y2="104" stroke="{RULE}" stroke-width="1.6"/>'
s += text(95, 205, "pretrained weights", MUTED, 13, text_anchor="middle") + text(95, 222, "(Hugging Face Hub)", MUTED, 13, text_anchor="middle")
s += box(242, 72, 190, 64, f"{PRIMARY}22", PRIMARY) + text(337, 100, "braindecode", PRIMARY, 19, text_anchor="middle", font_weight="700")
s += text(337, 122, "one API for EEG models", INK, 13, text_anchor="middle")
s += arrow(438, 104, 488, 104)
s += box(494, 72, 190, 64, f"{ACCENT}22", ACCENT) + text(589, 100, "notebook 03", INK, 17, text_anchor="middle", font_weight="700")
s += text(589, 122, "runs on Colab", INK, 13, text_anchor="middle")
s += arrow(690, 104, 740, 104)
s += box(746, 72, 214, 64, CARD, INK) + text(853, 100, "every result", INK, 16, text_anchor="middle", font_weight="700")
s += text(853, 122, "of this part, one section each", INK, 13, text_anchor="middle")
save("eeg_repro.svg", 980, 230, s)
