"""SVG figures of the backbones (decoder against recurrent, rollout and its fix, encoder and its cost) and of what a token is.

Run from this folder: python arch_figs.py. Elements with an id are revealed by @svg[steps=...].
"""
import json
from pathlib import Path

INK, MUTED, PRIMARY, ACCENT, TINT, RULE = "#24221d", "#716b5e", "#1f6f50", "#a8680f", "#e8e0cb", "#c4b89a"
HERE = Path(__file__).parent
TW, TH, GAP = 40, 34, 8
HEAD = (f'<defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
        f'<path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>'
        f'<marker id="aha" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
        f'<path d="M0,0 L10,5 L0,10 z" fill="{ACCENT}"/></marker></defs>')


def tok(x, y, kind, w=TW, h=TH):
    """One patch token: ctx (observed), gen (generated, fed back), mask (to fill), cached, redo (recomputed)."""
    style = {"ctx": f'fill="{PRIMARY}" fill-opacity=".85"',
             "gen": f'fill="{TINT}" stroke="{ACCENT}" stroke-width="1.5" stroke-dasharray="4 3"',
             "mask": f'fill="{TINT}" stroke="{ACCENT}" stroke-width="1.5"',
             "cached": f'fill="{RULE}" fill-opacity=".6"',
             "redo": f'fill="{ACCENT}" fill-opacity=".8"'}[kind]
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" {style}/>'
    if kind == "mask":
        s += f'<text x="{x + w / 2}" y="{y + h / 2 + 6}" text-anchor="middle" fill="{MUTED}" font-size="17">?</text>'
    return s


def cx(j, x0=20):
    return x0 + j * (TW + GAP) + TW / 2


def text(x, y, s, fill=INK, size=16, **kw):
    attrs = "".join(f' {k.replace("_", "-")}="{v}"' for k, v in kw.items())
    return f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}"{attrs}>{s}</text>'


def save(name, w, h, parts):
    (HERE / name).write_text("\n".join([f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-size="16">', HEAD, *parts, "</svg>"]))


# Decoder: roll out patch by patch, then the masked horizon in one pass
roll = text(20, 24, "Causal backbone, next patch", PRIMARY, 19, font_weight="600")
roll += "".join(tok(cx(j) - TW / 2, 38, "ctx" if j < 4 else "gen") for j in range(7))
for k, j in enumerate(range(3, 6)):
    roll += (f'<path d="M{cx(j)},{38 + TH + 3} Q{(cx(j) + cx(j + 1)) / 2},{38 + TH + 28} {cx(j + 1) - 4},{38 + TH + 4}" '
             f'fill="none" stroke="{ACCENT}" stroke-width="1.6" marker-end="url(#aha)"/>')
    roll += text((cx(j) + cx(j + 1)) / 2, 38 + TH + 44, f"pass {k + 1}", ACCENT, 14, text_anchor="middle")
roll += text(20, 146, "errors feed back · TimesFM 2.5, Moirai 2.0, Sundial", MUTED, 15)
fix = text(20, 196, "Masked horizon, same causal backbone", PRIMARY, 19, font_weight="600")
fix += "".join(tok(cx(j) - TW / 2, 210, "ctx" if j < 4 else "mask") for j in range(7))
x1, x2 = cx(4) - TW / 2, cx(6) + TW / 2
fix += f'<path d="M{x1},{210 + TH + 6} v8 H{x2} v-8" fill="none" stroke="{ACCENT}" stroke-width="1.6"/>'
fix += text((x1 + x2) / 2, 210 + TH + 34, "one pass", ACCENT, 15, text_anchor="middle")
fix += text(20, 306, "TiRex, TimesFM 3, t0, Toto 2.0, Timestral", MUTED, 15)
save("decoder.svg", 420, 320, [f'<g id="roll">{roll}</g>', f'<g id="fix">{fix}</g>'])

# Encoder: every token sees every other, known-future covariates under the future patches, and the cost of no cache
y0 = 92
enc = "".join(tok(cx(j) - TW / 2, y0, "ctx" if j < 4 else "mask") for j in range(7))
enc += "".join(f'<path d="M{cx(i)},{y0} Q{(cx(i) + cx(j)) / 2},{y0 - 10 - 7 * (j - i)} {cx(j)},{y0}" fill="none" stroke="{INK}" stroke-width=".9" stroke-opacity=".55"/>'
               for i in range(7) for j in range(i + 1, 7))
enc += text(cx(6) + TW / 2 + 14, y0 + TH / 2 + 6, "one pass, both ways", ACCENT, 16)
enc += text(20, 22, "Chronos-2, Chronos-3, Moirai, Moment", MUTED, 15)
w, h, g = 24, 20, 4
cost = text(20, 230, "Next forecast origin, one more patch", INK, 16, font_weight="600")
for r, (label, kinds) in enumerate([("decoder: the rest is cached", ["cached"] * 7 + ["ctx"]),
                                    ("encoder: all re-encoded", ["redo"] * 8)]):
    yy = 244 + r * 34
    cost += "".join(tok(20 + j * (w + g), yy, k, w, h) for j, k in enumerate(kinds))
    cost += text(20 + 8 * (w + g) + 10, yy + 15, label, ACCENT if r else MUTED, 15)
save("encoder.svg", 580, 310, [f'<g id="enc">{enc}</g>', f'<g id="enc_cost">{cost}</g>'])

# Decoder and recurrent: causal attention to every earlier token against one state carried along
dec = text(20, 22, "Decoder: attends to every earlier token", PRIMARY, 19, font_weight="600")
# The last two tokens are masked and only the first of them reads the past: one causal step, not the both-ways encoder
dec += "".join(tok(cx(j) - TW / 2, 80, "ctx" if j < 5 else "mask") for j in range(7))
dec += "".join(f'<path d="M{cx(i)},80 Q{(cx(i) + cx(j)) / 2},{70 - 5 * (j - i)} {cx(j)},80" fill="none" stroke="{INK}" stroke-width=".9" stroke-opacity=".55"/>'
               for j in range(1, 6) for i in range(j))
rec = text(20, 150, "Recurrent: carries one state", PRIMARY, 19, font_weight="600")
rec += "".join(tok(cx(j) - TW / 2, 164, "ctx" if j < 5 else "mask") for j in range(7))
for j in range(7):
    rec += f'<rect x="{cx(j) - 13}" y="{164 + TH + 22}" width="26" height="22" rx="4" fill="none" stroke="{INK}" stroke-width="1.3"/>'
    # the context feeds the state, the state emits the two masked tokens
    y1, y2 = (164 + TH + 2, 164 + TH + 20) if j < 5 else (164 + TH + 20, 164 + TH + 4)
    rec += f'<line x1="{cx(j)}" y1="{y1}" x2="{cx(j)}" y2="{y2}" stroke="{INK}" marker-end="url(#ah)"/>'
    if j < 6:
        rec += f'<line x1="{cx(j) + 13}" y1="{164 + TH + 33}" x2="{cx(j + 1) - 15}" y2="{164 + TH + 33}" stroke="{INK}" marker-end="url(#ah)"/>'
rec += text(cx(6) + TW / 2 + 16, 164 + TH + 38, "level, phase", MUTED, 15)
cost = text(cx(6) + TW / 2 + 16, 80 + TH / 2 + 7, "n² pairs", ACCENT, 20, font_weight="600")
cost += text(cx(6) + TW / 2 + 16, 164 + TH / 2 + 7, "n steps", PRIMARY, 20, font_weight="600")
save("causal.svg", 580, 260, [f'<g id="dec">{dec}</g>', f'<g id="rec">{rec}</g>', f'<g id="causal_cost">{cost}</g>'])

# What a token is: a value quantized to a bin, a patch embedded as a vector, a time step as a table row
day = json.loads((HERE / "sebastopol_week.json").read_text())["week"][24:72]
PX, PY, PWD, PHT = 0, 60, 240, 90
sx = lambda x0, t: x0 + PWD * t / (len(day) - 1)
sy = lambda v: PY + PHT * (1 - v / (1.1 * max(day)))
line = lambda x0: f'<path d="M' + " L".join(f"{sx(x0, t):.1f},{sy(v):.1f}" for t, v in enumerate(day)) + f'" fill="none" stroke="{PRIMARY}" stroke-width="2"/>'
panels = []
x0 = 20
value = text(x0, 24, "A value → a bin", PRIMARY, 19, font_weight="600")
value += "".join(f'<line x1="{x0}" y1="{y}" x2="{x0 + PWD}" y2="{y}" stroke="{RULE}" stroke-width=".7"/>' for y in range(PY, PY + PHT + 1, 9))
value += line(x0) + "".join(f'<circle cx="{sx(x0, t):.1f}" cy="{sy(v):.1f}" r="1.6" fill="{PRIMARY}"/>' for t, v in enumerate(day))
t0 = 32
value += f'<circle cx="{sx(x0, t0):.1f}" cy="{sy(day[t0]):.1f}" r="5" fill="{ACCENT}"/>'
value += f'<line x1="{sx(x0, t0):.1f}" y1="{sy(day[t0]) + 6:.1f}" x2="{sx(x0, t0):.1f}" y2="{PY + PHT + 22}" stroke="{ACCENT}" stroke-width="1.5" marker-end="url(#aha)"/>'
value += f'<rect x="{sx(x0, t0) - 26:.1f}" y="{PY + PHT + 26}" width="52" height="26" rx="5" fill="{ACCENT}" fill-opacity=".85"/>'
value += text(sx(x0, t0), PY + PHT + 44, "bin k", "white", 14, text_anchor="middle")
value += text(x0, 262, "one token per step", INK, 16) + text(x0, 286, "Chronos: 4096 tokens, like words", MUTED, 15)
x0 = 320
patch = text(x0, 24, "A patch → a vector", PRIMARY, 19, font_weight="600")
for k in range(4):
    a, b = sx(x0, 12 * k), sx(x0, min(12 * k + 12, len(day) - 1))
    patch += f'<rect x="{a:.1f}" y="{PY - 4}" width="{b - a:.1f}" height="{PHT + 8}" fill="{TINT}" fill-opacity="{.9 if k % 2 else .35}"/>'
    patch += f'<line x1="{(a + b) / 2:.1f}" y1="{PY + PHT + 6}" x2="{(a + b) / 2:.1f}" y2="{PY + PHT + 22}" stroke="{INK}" marker-end="url(#ah)"/>'
    patch += tok((a + b) / 2 - 22, PY + PHT + 26, "ctx", 44, 26)
patch += line(x0)
patch += text(x0, 262, "one token per 16 to 32 steps", INK, 16) + text(x0, 286, "TimesFM 32, Chronos-2 16, most models", MUTED, 15)
x0 = 620
row = text(x0, 24, "A time step → a row", PRIMARY, 19, font_weight="600")
for c, name in enumerate(["hour", "day", "hol.", "y"]):
    row += text(x0 + 25 + c * 60, PY + 4, name, MUTED, 14, text_anchor="middle")
for r in range(6):
    for c in range(4):
        fut = r >= 4 and c == 3
        hl = r == 2
        style = f'fill="{TINT}" stroke="{ACCENT}"' if fut else f'fill="{PRIMARY if c == 3 else "#5b8a72"}" fill-opacity="{.85 if c == 3 else .5}"'
        row += f'<rect x="{x0 + c * 60}" y="{PY + 14 + r * 22}" width="50" height="16" rx="3" {style}/>'
    if r == 2:
        row += f'<rect x="{x0 - 5}" y="{PY + 14 + r * 22 - 4}" width="240" height="24" rx="5" fill="none" stroke="{ACCENT}" stroke-width="2"/>'
row += text(x0, 262, "one token per step, with its features", INK, 16) + text(x0, 286, "TabPFN-TS, TabICL", MUTED, 15)
save("tokens.svg", 880, 300, [f'<g id="value">{value}</g>', f'<g id="patch">{patch}</g>', f'<g id="row">{row}</g>'])

# Alternating attention on the token grid: the ? reads its row (time layer), then its column (variate layer), so the whole grid
CW, CH, CG = 30, 22, 5
ROWS = [PRIMARY, "#5b8a72", ACCENT]
def mini_grid(x0, y0, reached=()):
    s = ""
    for i, colour in enumerate(ROWS):
        for j in range(6):
            x, y = x0 + j * (CW + CG), y0 + i * (CH + CG)
            if j == 5 and i == 0:
                s += f'<rect x="{x}" y="{y}" width="{CW}" height="{CH}" rx="4" fill="{TINT}" stroke="{ACCENT}" stroke-width="2"/>'
                s += text(x + CW / 2, y + 16, "?", INK, 14, text_anchor="middle", font_weight="600")
            elif j == 5 and i == 1:
                s += f'<rect x="{x}" y="{y}" width="{CW}" height="{CH}" rx="4" fill="none" stroke="{RULE}" stroke-dasharray="4 3"/>'
            else:
                s += f'<rect x="{x}" y="{y}" width="{CW}" height="{CH}" rx="4" fill="{colour}" fill-opacity="{.85 if reached == "all" or (i, j) in reached else .25}"/>'
    return s
gw, gh = 6 * (CW + CG) - CG, 3 * (CH + CG) - CG
panels = [("tl", "Time layer", "the ? reads its row", {(0, j) for j in range(5)}),
          ("vl", "Variate layer", "then its column, whose tokens", {(2, 5)}),
          ("both", "One of each", "the ? has read the whole grid", "all")]
parts = []
for k, (gid, title, note, reached) in enumerate(panels):
    x0 = 20 + 300 * k
    body = text(x0, 24, title, PRIMARY, 19, font_weight="600") + mini_grid(x0, 42, reached)
    if gid == "tl":
        body += f'<rect x="{x0 - 5}" y="37" width="{gw + 10}" height="{CH + 10}" rx="7" fill="none" stroke="{PRIMARY}" stroke-width="2.5"/>'
    if gid == "vl":
        body += f'<rect x="{x0 + 5 * (CW + CG) - 5}" y="37" width="{CW + 10}" height="{gh + 10}" rx="7" fill="none" stroke="{ACCENT}" stroke-width="2.5"/>'
        body += text(x0, 42 + gh + 50, "already read their rows", MUTED, 15)
    body += text(x0, 42 + gh + 30, note, MUTED, 15)
    parts.append(f'<g id="{gid}">{body}</g>')
stack = text(20, 200, "Layers alternate:", INK, 16, font_weight="600")
stack += text(20, 220, "t0: 1 in 3", MUTED, 13) + text(20, 236, "Chronos-2, TimesFM 3: 1 in 2", MUTED, 13)
for j, kind in enumerate(["time", "time", "variate", "time", "time", "variate", "time", "time"]):
    stack += tok(170 + j * 66, 184, "ctx" if kind == "time" else "redo", 60, 24)
    stack += text(170 + j * 66 + 30, 201, kind, "white", 13, text_anchor="middle")
stack += text(220, 236, "cost V·T² + T·V², against (V·T)² for full attention over the grid", MUTED, 15)
parts[-1] = parts[-1][:-4] + stack + "</g>"
save("crisscross.svg", 880, 250, parts)


# Rolling origins: each forecast reads only its past, and the truth of one origin is the context of the next
def window(row, origin, label):
    y = 30 + 62 * row
    return (text(20, y + 23, label, MUTED, 16)
            + f'<rect x="120" y="{y}" width="{origin - 120}" height="34" rx="5" fill="{PRIMARY}" fill-opacity=".85"/>'
            + f'<rect x="{origin}" y="{y}" width="120" height="34" rx="5" fill="{TINT}" stroke="{ACCENT}" stroke-width="1.5"/>'
            + f'<line x1="{origin}" y1="{y - 6}" x2="{origin}" y2="{y + 40}" stroke="{INK}" stroke-width="2"/>')


first = window(0, 420, "origin 1") + text(440, 22, "truth", ACCENT, 15) + text(140, 22, "context", PRIMARY, 15)
rolling = window(1, 540, "origin 2") + window(2, 660, "origin 3")
leak = (f'<rect x="420" y="27" width="120" height="173" rx="6" fill="{ACCENT}" fill-opacity=".12" stroke="{ACCENT}" stroke-width="2" stroke-dasharray="6 4"/>'
        + text(560, 236, "the truth of origin 1 is in the context of origins 2 and 3", ACCENT, 16, text_anchor="middle"))
axis = f'<line x1="110" y1="214" x2="800" y2="214" stroke="{RULE}" marker-end="url(#ah)"/>' + text(806, 219, "time", MUTED, 15)
save("rolling_origins.svg", 860, 250, [axis, first, f'<g id="rolling">{rolling}</g>', f'<g id="leak">{leak}</g>'])
