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
        ("Sparse by region", "CSBrain", lambda c, t: c in (0, 1) and t in (1, 2, 3)), ("Space, then time", "EEGPT, LUNA", None)]
s = ""
for k, (name, who, on) in enumerate(pats):
    x0 = 40 + 240 * k
    s += text(x0 + 75, 22, name, PRIMARY, 17, text_anchor="middle", font_weight="700") + text(x0 + 75, 42, who, MUTED, 13, text_anchor="middle")
    for c in range(4):
        for t in range(6):
            me = (c, t) == (1, 2)
            lit = on is not None and on(c, t)
            s += cell(x0 + 26 * t, 56 + 26 * c, 22, INK if me else ("#9cc3b0" if lit else CARD), INK if me else PRIMARY)
    if on is None:
        s += "".join(f'<line x1="{x0 + 26 * t + 11}" y1="160" x2="{x0 + 26 * t + 11}" y2="174" stroke="{ACCENT}" stroke-width="1.5" marker-end="url(#eah)"/>' for t in range(6))
        s += "".join(cell(x0 + 26 * t, 178, 22, ACCENT, ACCENT, .4) for t in range(6))
s += text(40, 196, "time →, rows = electrodes", MUTED, 13)
save("eeg_attention.svg", 980, 210, s)

# Model scaling on a log axis of parameters
D, XL = 165, 60
lx = lambda e: XL + (e - 5) * D
s = f'<line x1="{XL}" y1="120" x2="{lx(10) + 20}" y2="120" stroke="{RULE}" stroke-width="2"/>'
for e, lab in [(5, "100K"), (6, "1M"), (7, "10M"), (8, "100M"), (9, "1B"), (10, "10B")]:
    s += f'<line x1="{lx(e)}" y1="114" x2="{lx(e)}" y2="126" stroke="{RULE}"/>' + text(lx(e), 142, lab, MUTED, 13, text_anchor="middle")
s += text(XL - 10, 125, "params", MUTED, 13, text_anchor="end")
for e, name, up, note, color in [(5.18, "CTNet", 1, ["~150K, specialist:", "competitive (NeuralBench)"], ACCENT), (6.69, "CBraMod", 1, ["~4.9M"], PRIMARY),
                                 (7.00, "EEGPT", 0, ["10M, on par", "with CBraMod"], PRIMARY), (7.84, "REVE", 1, ["69M: no better than", "compact models"], PRIMARY),
                                 (8.17, "CodeBrain", 0, ["up to 147M"], PRIMARY), (9.23, "NeuroLM", 1, ["1.7B: below", "LaBraM downstream"], PRIMARY)]:
    x = lx(e)
    s += f'<circle cx="{x}" cy="120" r="6" fill="{color}"/>'
    if up:
        s += f'<line x1="{x}" y1="112" x2="{x}" y2="96" stroke="{color}" stroke-opacity=".6"/>' + text(x, 90, name, color, 15, text_anchor="middle", font_weight="700")
        s += lines(x, 90 - 18 * len(note), note, INK, 13, text_anchor="middle")
    else:
        s += f'<line x1="{x}" y1="128" x2="{x}" y2="150" stroke="{color}" stroke-opacity=".6"/>' + text(x, 168, name, color, 15, text_anchor="middle", font_weight="700")
        s += lines(x, 186, note, INK, 13, text_anchor="middle")
save("eeg_scaling.svg", 980, 215, s)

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
for k, t in enumerate(["Does the spatial mechanism help?", "Which layer should we read?", "How many labels are needed?", "Is an EEG FM better than a generic TSFM?"]):
    y = 44 + 63 * k
    q_y.append(y + 22)
    s += f'<rect x="650" y="{y}" width="300" height="44" rx="5" fill="{CARD}" stroke="{INK}" stroke-opacity=".4"/>' + text(800, y + 27, t, INK, 15, text_anchor="middle")
for a, b in [(0, 0), (1, 0), (2, 1), (2, 2), (3, 3), (4, 3)]:
    s += f'<line x1="547" y1="{open_y[a]}" x2="646" y2="{q_y[b]}" stroke="{RULE}" stroke-width="1.6" marker-end="url(#eor)"/>'
save("eeg_open.svg", 980, 300, s)
