"""SVG figures of the TSFM part: forecasting as a masked autoencoder, and the two attention masks.

Run from this folder: python tsfm_figs.py. Elements with an id are revealed by @svg[steps=...].
"""
import json
from pathlib import Path

import numpy as np

INK, MUTED, PRIMARY, ACCENT, TINT, RULE, PAPER = "#24221d", "#716b5e", "#1f6f50", "#a8680f", "#e8e0cb", "#c4b89a", "#f5f0e4"
HERE = Path(__file__).parent
data = json.loads((HERE / "sebastopol_week.json").read_text())
week, future = np.array(data["week"]), np.array(data["future"])


def path(xs, ys):
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))


# Forecasting as a masked autoencoder: 9 daily patches, the last two masked
left, width, top, height, patch_h = 30, 720, 30, 110, 24
n = len(week) + len(future)
X = lambda h: left + width * h / n
Y = lambda v: top + height * (1 - v / (1.1 * week.max()))
n_patch, n_ctx = n // patch_h, len(week) // patch_h
el = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 330" font-size="15">',
      # The whole window, future included: the mask step then hides the future
      f'<path d="{path(X(np.arange(n)), Y(np.concatenate([week, future])))}" fill="none" stroke="{PRIMARY}" stroke-width="2"/>',
      f'<text x="{left}" y="{top - 10}" fill="{MUTED}">one week of the Sébastopol counter, hourly</text>']
el.append(f'<g id="mask"><rect x="{X(n_ctx * patch_h)}" y="{top - 2}" width="{X(n) - X(n_ctx * patch_h) + 2}" '
          f'height="{height + 4}" fill="{TINT}"/>'
          f'<text x="{X(n_ctx * patch_h) + 4}" y="{top + height + 18}" fill="{ACCENT}" font-weight="600">future, masked</text></g>')
# After the mask, so that the patch lines and the question marks split the masked future too
el.append('<g id="patches">' + "".join(
    f'<line x1="{X(i * patch_h)}" y1="{top}" x2="{X(i * patch_h)}" y2="{top + height}" stroke="{RULE}" stroke-dasharray="4 3"/>'
    for i in range(1, n_patch)) + "".join(
    f'<text x="{X((i + .5) * patch_h)}" y="{top + 65}" text-anchor="middle" font-size="30" fill="{MUTED}">?</text>'
    for i in range(n_ctx, n_patch)) + f'<text x="{X(n) + 10}" y="{top + 90}" fill="{MUTED}">patches</text>'
    f'<text x="{X(n) + 10}" y="{top + 108}" fill="{MUTED}">of 24 steps</text></g>')
tok_y, size = 195, 34
tokens = "".join(
    f'<line x1="{X((i + .5) * patch_h)}" y1="{top + height + 26}" x2="{X((i + .5) * patch_h)}" y2="{tok_y - 4}" stroke="{RULE}" stroke-width="1.5"/>'
    f'<rect x="{X((i + .5) * patch_h) - size / 2}" y="{tok_y}" width="{size}" height="{size}" rx="5" '
    f'fill="{PRIMARY if i < n_ctx else TINT}" stroke="{PRIMARY if i < n_ctx else RULE}"/>'
    + (f'<text x="{X((i + .5) * patch_h)}" y="{tok_y + 23}" text-anchor="middle" fill="{MUTED}">M</text>' if i >= n_ctx else "")
    for i in range(n_patch))
el.append(f'<g id="tokens">{tokens}<text x="{X(n) + 10}" y="{tok_y + 22}" fill="{MUTED}">one token per patch</text></g>')
el.append(f'<g id="model"><rect x="{left}" y="{tok_y + 50}" width="{width}" height="44" rx="6" fill="none" stroke="{INK}" stroke-width="1.5"/>'
          f'<text x="{left + width / 2}" y="{tok_y + 78}" text-anchor="middle" fill="{INK}">transformer: the masked tokens read the context</text></g>')
fx = X(len(week) + np.arange(len(future)))
el.append(f'<g id="forecast"><path d="{path(fx, Y(1.25 * future))} L{path(fx[::-1], Y(.75 * future[::-1]))[1:]} Z" fill="{ACCENT}" fill-opacity=".3"/>'
          f'<path d="{path(fx, Y(future))}" fill="none" stroke="{ACCENT}" stroke-width="2" stroke-dasharray="5 3"/>'
          f'<text x="{X(n) + 10}" y="{top + 20}" fill="{ACCENT}" font-weight="600">quantiles,</text>'
          f'<text x="{X(n) + 10}" y="{top + 38}" fill="{ACCENT}" font-weight="600">pinball loss</text></g>')
el.append("</svg>")
(HERE / "mae.svg").write_text("\n".join(el))

# The two attention masks: rows are queries, columns keys, the last two tokens are the future
cell, n_tok, n_fut = 30, 7, 2
out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 320" font-size="15">']
for k, (name, causal) in enumerate([("Encoder-only: full attention", False), ("Decoder: causal attention", True)]):
    x0, y0 = 60 + 330 * k, 50
    out.append(f'<text x="{x0 + cell * n_tok / 2}" y="{y0 - 18}" text-anchor="middle" fill="{PRIMARY}" font-weight="600">{name}</text>')
    for i in range(n_tok):
        for j in range(n_tok):
            on = j <= i or not causal
            colour = ACCENT if i >= n_tok - n_fut else PRIMARY
            out.append(f'<rect x="{x0 + j * cell + 1}" y="{y0 + i * cell + 1}" width="{cell - 2}" height="{cell - 2}" rx="3" '
                       f'fill="{colour if on else TINT}" fill-opacity="{.85 if on else 1}"/>')
    out.append(f'<text x="{x0 + cell * (n_tok - n_fut) / 2}" y="{y0 + cell * n_tok + 22}" text-anchor="middle" fill="{MUTED}">context</text>'
               f'<text x="{x0 + cell * (n_tok - n_fut / 2)}" y="{y0 + cell * n_tok + 22}" text-anchor="middle" fill="{ACCENT}">future</text>'
               f'<text x="{x0 - 10}" y="{y0 + cell * n_tok / 2}" text-anchor="end" fill="{MUTED}" font-size="13">query</text>'
               f'<text x="{x0 + cell * n_tok / 2}" y="{y0 + cell * n_tok + 42}" text-anchor="middle" fill="{MUTED}" font-size="13">key: the token read</text>')
out.append("</svg>")
(HERE / "attention.svg").write_text("\n".join(out))

# The token grid: one row of patches per variate, the last two columns are the horizon
cw, ch, n_ctx, n_fut = 46, 34, 7, 2
gx, gy = 190, 40
rows = [("bikes", "target", PRIMARY), ("weather", "past only", "#5b8a72"), ("holiday", "known future", ACCENT)]
gcx = lambda j: gx + cw * j + cw / 2
gcy = lambda i: gy + 46 * i + ch / 2
out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 230" font-size="15">', '<g id="grid">']
for i, (name, role, colour) in enumerate(rows):
    out.append(f'<text x="{gx - 14}" y="{gcy(i) - 2}" text-anchor="end" fill="{INK}" font-weight="600">{name}</text>'
               f'<text x="{gx - 14}" y="{gcy(i) + 15}" text-anchor="end" fill="{MUTED}" font-size="13">{role}</text>')
    for j in range(n_ctx + n_fut):
        future = j >= n_ctx
        x, y = gx + cw * j + 3, gy + 46 * i
        if future and i == 0:
            out.append(f'<rect x="{x}" y="{y}" width="{cw - 6}" height="{ch}" rx="5" fill="{TINT}" stroke="{RULE}"/>'
                       f'<text x="{gcx(j)}" y="{gcy(i) + 6}" text-anchor="middle" fill="{MUTED}">?</text>')
        elif future and i == 1:
            out.append(f'<rect x="{x}" y="{y}" width="{cw - 6}" height="{ch}" rx="5" fill="none" stroke="{RULE}" stroke-dasharray="4 3"/>')
        else:
            out.append(f'<rect x="{x}" y="{y}" width="{cw - 6}" height="{ch}" rx="5" fill="{colour}" fill-opacity=".85"/>')
out.append(f'<line x1="{gx + cw * n_ctx}" y1="{gy - 12}" x2="{gx + cw * n_ctx}" y2="{gy + 46 * 3}" stroke="{INK}" stroke-dasharray="5 4"/>'
           f'<text x="{gx + cw * n_ctx / 2}" y="{gy + 46 * 3 + 16}" text-anchor="middle" fill="{MUTED}">context patches</text>'
           f'<text x="{gx + cw * (n_ctx + n_fut / 2)}" y="{gy + 46 * 3 + 16}" text-anchor="middle" fill="{ACCENT}">horizon</text></g>')
(HERE / "grid_rows.svg").write_text("\n".join(out + ["</svg>"]))
# Time attention: the first horizon token of the target reads the patches before it in its row
arcs = "".join(f'<path d="M{gcx(j)},{gy - 2} Q{(gcx(j) + gcx(n_ctx)) / 2},{gy - 26 - 2 * (n_ctx - j)} {gcx(n_ctx)},{gy - 2}" '
               f'fill="none" stroke="{PRIMARY}" stroke-width="1.6"/>' for j in range(n_ctx))
out.append(f'<g id="time">{arcs}<text x="{gx + cw * (n_ctx + n_fut) + 14}" y="{gy - 8}" fill="{PRIMARY}" font-weight="600">time attention:</text>'
           f'<text x="{gx + cw * (n_ctx + n_fut) + 14}" y="{gy + 10}" fill="{PRIMARY}">along a row</text></g>')
# Variate attention: one column, the variates at the same patch read each other
col = n_ctx
out.append(f'<g id="variate"><rect x="{gx + cw * col - 1}" y="{gy - 6}" width="{cw + 2}" height="{46 * 2 + ch + 12}" rx="7" fill="none" '
           f'stroke="{ACCENT}" stroke-width="3"/><text x="{gx + cw * (n_ctx + n_fut) + 14}" y="{gcy(1) - 2}" fill="{ACCENT}" font-weight="600">variate attention:</text>'
           f'<text x="{gx + cw * (n_ctx + n_fut) + 14}" y="{gcy(1) + 16}" fill="{ACCENT}">along a column</text></g>')
# The asymmetric mask: the holiday informs the target, the target never flows back
ax = gx + cw * col - 14
out.append(f'<g id="mask"><defs><marker id="head" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
           f'<path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker></defs>'
           f'<path d="M{ax},{gcy(2)} C{ax - 30},{gcy(2) - 30} {ax - 30},{gcy(0) + 30} {ax},{gcy(0) + 4}" fill="none" stroke="{INK}" stroke-width="2" marker-end="url(#head)"/>'
           f'<text x="{gx + cw * (n_ctx + n_fut) + 14}" y="{gcy(2) - 2}" fill="{INK}" font-weight="600">covariates inform targets,</text>'
           f'<text x="{gx + cw * (n_ctx + n_fut) + 14}" y="{gcy(2) + 16}" fill="{INK}">targets never flow back</text></g>')
(HERE / "grid_mask.svg").write_text("\n".join(out + ["</svg>"]))
(HERE / "grid.svg").write_text("\n".join(out[:-1] + ["</svg>"]))

# Three training masks on a window of 10 patches: the next patch, random patches, contiguous blocks
n_p, pw, ph = 10, 44, 30
mx, my = 230, 30
masks = [("next", "next patch", "then roll out", {6}),
         ("random", "random patches", "MAE, Moment", {1, 4, 6, 8}),
         ("cpm", "contiguous block", "TiRex CPM, in training", {3, 4, 5}),
         ("infer", "block at the end", "the forecast", {7, 8, 9})]
out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 250" font-size="15">']
nums = []
for i, (gid, name, note, hidden) in enumerate(masks):
    y = my + 56 * i
    cells = "".join(f'<rect x="{mx + pw * j + 2}" y="{y}" width="{pw - 4}" height="{ph}" rx="4" '
                    + (f'fill="{TINT}" stroke="{ACCENT}" stroke-width="2"/>' if j in hidden else
                       ('fill="none" stroke="#c4b89a" stroke-dasharray="3 3"/>' if gid == "next" and j > 6 else f'fill="{PRIMARY}" fill-opacity=".8"/>'))
                    for j in range(n_p))
    # Each hidden patch is numbered by its distance to the last known patch before it
    labels = "".join(f'<text x="{mx + pw * j + pw / 2}" y="{y + ph / 2 + 6}" text-anchor="middle" fill="{ACCENT}" font-weight="600">{j - max(k for k in range(j) if k not in hidden)}</text>'
                     for j in sorted(hidden))
    # The numbers of the training rows come in their own step, after the CPM row; the forecast row shows them with it
    if gid == "infer":
        cells += labels
    else:
        nums.append(labels)
    out.append(f'<g id="{gid}"><text x="{mx - 14}" y="{y + 13}" text-anchor="end" fill="{INK}" font-weight="600">{name}</text>'
               f'<text x="{mx - 14}" y="{y + 30}" text-anchor="end" fill="{MUTED}" font-size="13">{note}</text>{cells}</g>')
out.append(f'<text x="{mx + pw * n_p + 40}" y="{my + 20}" fill="{MUTED}" font-size="13">hidden patch</text>'
           f'<rect x="{mx + pw * n_p + 12}" y="{my + 6}" width="20" height="18" rx="3" fill="{TINT}" stroke="{ACCENT}" stroke-width="2"/>'
           f'<g id="num">{"".join(nums)}'
           f'<text x="{mx + pw * n_p + 12}" y="{my + 44}" fill="{MUTED}" font-size="13">n: patches since</text>'
           f'<text x="{mx + pw * n_p + 12}" y="{my + 60}" fill="{MUTED}" font-size="13">the last known one</text></g>')
out.append("</svg>")
(HERE / "masks.svg").write_text("\n".join(out))

# A causal prior: two roots, a target driven by both with a lag, a decoy driven by the weather only
rng = np.random.default_rng(3)
T = 200
t = np.arange(T)
temp = np.convolve(rng.normal(size=T + 30), np.ones(30) / 30, "valid")[:T] * 3 + np.sin(2 * np.pi * t / 50)
events = np.zeros(T)
for s in (60, 140):
    events[s:s + 8] = 1
target = np.sin(2 * np.pi * t / 10) * 0.6 + np.tanh(np.roll(temp, 5)) * 1.5 - 1.8 * events + rng.normal(scale=.15, size=T)
decoy = 0.8 * np.roll(temp, -3) ** 2 / 3 + rng.normal(scale=.2, size=T)
nodes = [("temp", "base series", "GP kernels", temp, "#5b8a72"), ("events", "events", "level shifts, closures", events, ACCENT),
         ("target", "target", "lagged, nonlinear", target, PRIMARY), ("decoy", "decoy", "no effect on the target", decoy, MUTED)]
pos = {"temp": (60, 60), "events": (60, 200), "target": (210, 130), "decoy": (210, 240)}
sx, sw, shh = 470, 300, 44
out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 290" font-size="15">',
       f'<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker></defs>']
edges = {"roots": [], "edges": [("temp", "target"), ("events", "target"), ("temp", "decoy")]}
for k, (gid, label, note, values, colour) in enumerate(nodes):
    x, y = pos[gid]
    yy = 30 + 66 * k
    v = (values - values.min()) / (np.ptp(values) or 1)
    series = path(sx + sw * t / (T - 1), yy + shh * (1 - v))
    out.append(f'<g id="n_{gid}"><circle cx="{x}" cy="{y}" r="30" fill="{colour}" fill-opacity=".9"/>'
               f'<text x="{x}" y="{y + 5}" text-anchor="middle" fill="{PAPER}" font-weight="600" font-size="14">{gid}</text>'
               f'<path d="{series}" fill="none" stroke="{colour}" stroke-width="2"/>'
               f'<text x="{sx - 12}" y="{yy + 18}" text-anchor="end" fill="{colour}" font-weight="600" font-size="14">{gid}</text>'
               f'<text x="{sx - 12}" y="{yy + 35}" text-anchor="end" fill="{MUTED}" font-size="13">{note}</text></g>')
arrows = "".join(f'<line x1="{pos[a][0] + 30 * (pos[b][0] - pos[a][0]) / np.hypot(pos[b][0] - pos[a][0], pos[b][1] - pos[a][1])}" '
                 f'y1="{pos[a][1] + 30 * (pos[b][1] - pos[a][1]) / np.hypot(pos[b][0] - pos[a][0], pos[b][1] - pos[a][1])}" '
                 f'x2="{pos[b][0] - 33 * (pos[b][0] - pos[a][0]) / np.hypot(pos[b][0] - pos[a][0], pos[b][1] - pos[a][1])}" '
                 f'y2="{pos[b][1] - 33 * (pos[b][1] - pos[a][1]) / np.hypot(pos[b][0] - pos[a][0], pos[b][1] - pos[a][1])}" '
                 f'stroke="{INK}" stroke-width="2" marker-end="url(#arr)"/>' for a, b in edges["edges"])
out.append(f'<g id="edges">{arrows}</g>')
roles = [("temp", "past only"), ("events", "known future"), ("target", "target"), ("decoy", "known future")]
out.append('<g id="roles">' + "".join(f'<text x="{sx + sw + 10}" y="{30 + 66 * k + 26}" fill="{INK}" font-weight="600" font-size="14">{r}</text>'
                                      for k, (_, r) in enumerate(roles)) + "</g>")
out.append("</svg>")
(HERE / "dag_prior.svg").write_text("\n".join(out))

# Four backbones on the same 4 context and 2 future patches, one panel each
tw, th, gap = 28, 26, 5
def tokens(x0, y0, n_ctx=4, n_fut=2, fut_style="masked"):
    s = ""
    for j in range(n_ctx + n_fut):
        x = x0 + j * (tw + gap)
        if j < n_ctx:
            s += f'<rect x="{x}" y="{y0}" width="{tw}" height="{th}" rx="4" fill="{PRIMARY}" fill-opacity=".85"/>'
        else:
            s += (f'<rect x="{x}" y="{y0}" width="{tw}" height="{th}" rx="4" fill="{TINT}" stroke="{ACCENT}" stroke-width="1.5"'
                  + (' stroke-dasharray="3 2"' if fut_style == "generated" else "") + "/>")
            s += f'<text x="{x + tw / 2}" y="{y0 + 16}" text-anchor="middle" fill="{MUTED}" font-size="12">?</text>'
    return s
tx = lambda x0, j: x0 + j * (tw + gap) + tw / 2
panels = [("dec", "Decoder", "causal, then roll out", "TimesFM 2.5, Moirai 2.0, Sundial"),
          ("rec", "Recurrent", "a state, linear cost", "TiRex, TempoPFN, Mamba4Cast"),
          ("enc", "Encoder", "all at once, both ways", "Chronos-2, Moirai, Moment"),
          ("tab", "Tabular", "time steps as rows", "TabICL, TabPFN-TS")]
out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 260" font-size="16">',
       f'<defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>'
       f'<marker id="aha" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="4" markerHeight="4" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{ACCENT}"/></marker></defs>']
for k, (gid, name, note, models) in enumerate(panels):
    x0, y0 = 20 + 230 * k, 110
    body = (f'<text x="{x0}" y="30" fill="{PRIMARY}" font-weight="600" font-size="22">{name}</text>'
            f'<text x="{x0}" y="54" fill="{MUTED}" font-size="17">{note}</text>'
            f'<text x="{x0}" y="245" fill="{INK}" font-size="15">{models}</text>')
    if gid == "dec":
        # Step 1: the context reads into the first placeholder. Step 2 (dec2): its prediction is fed back, and all read into the next one
        body += tokens(x0, y0, n_fut=1, fut_style="generated")
        body += "".join(f'<path d="M{tx(x0, j)},{y0} Q{(tx(x0, j) + tx(x0, 4)) / 2},{y0 - 12 - 6 * (4 - j)} {tx(x0, 4)},{y0}" fill="none" stroke="{INK}" stroke-width="1.2"/>' for j in range(4))
        # The next placeholder only comes with the second step
        dec2 = (tokens(x0 + 5 * (tw + gap), y0, n_ctx=0, n_fut=1, fut_style="generated")
                + f'<rect x="{x0 + 4 * (tw + gap)}" y="{y0}" width="{tw}" height="{th}" rx="4" fill="{ACCENT}"/>'
                + "".join(f'<path d="M{tx(x0, j)},{y0} Q{(tx(x0, j) + tx(x0, 5)) / 2},{y0 - 16 - 7 * (5 - j)} {tx(x0, 5)},{y0}" '
                          f'fill="none" stroke="{INK}" stroke-width="1.1"/>' for j in range(5))
                + f'<path d="M{tx(x0, 4)},{y0 + th + 3} Q{(tx(x0, 4) + tx(x0, 5)) / 2},{y0 + th + 40} {tx(x0, 5)},{y0 + th + 6}" fill="none" stroke="{ACCENT}" stroke-width="3" marker-end="url(#aha)"/>'
                + f'<text x="{(tx(x0, 4) + tx(x0, 5)) / 2}" y="{y0 + th + 46}" text-anchor="middle" fill="{ACCENT}" font-size="14" font-weight="600">fed back</text>')
    elif gid == "enc":
        body += tokens(x0, y0)
        body += "".join(f'<path d="M{tx(x0, i)},{y0} Q{(tx(x0, i) + tx(x0, j)) / 2},{y0 - 8 - 5 * (j - i)} {tx(x0, j)},{y0}" fill="none" stroke="{INK}" stroke-width=".8" stroke-opacity=".6"/>'
                        for i in range(6) for j in range(i + 1, 6))
        body += f'<text x="{tx(x0, 4) - 10}" y="{y0 + th + 22}" fill="{ACCENT}" font-size="15">one pass</text>'
    elif gid == "rec":
        body += tokens(x0, y0)
        for j in range(6):
            body += f'<rect x="{tx(x0, j) - 9}" y="{y0 + th + 18}" width="18" height="16" rx="3" fill="none" stroke="{INK}"/>'
            body += f'<line x1="{tx(x0, j)}" y1="{y0 + th}" x2="{tx(x0, j)}" y2="{y0 + th + 16}" stroke="{INK}" marker-end="url(#ah)"/>'
            if j < 5:
                body += f'<line x1="{tx(x0, j) + 9}" y1="{y0 + th + 26}" x2="{tx(x0, j + 1) - 11}" y2="{y0 + th + 26}" stroke="{INK}" marker-end="url(#ah)"/>'
        body += f'<text x="{x0}" y="{y0 + th + 52}" fill="{MUTED}" font-size="15">state carried along time</text>'
    else:
        cols = ["hour", "day", "hol.", "y"]
        for c, name_c in enumerate(cols):
            body += f'<text x="{x0 + 18 + c * 44}" y="{y0 - 34}" text-anchor="middle" fill="{MUTED}" font-size="14">{name_c}</text>'
        for r in range(6):
            for c in range(4):
                future = r >= 4 and c == 3
                body += (f'<rect x="{x0 + c * 44}" y="{y0 - 26 + r * 17}" width="38" height="13" rx="2" '
                         + (f'fill="{TINT}" stroke="{ACCENT}"/>' if future else f'fill="{PRIMARY if c == 3 else "#5b8a72"}" fill-opacity="{.85 if c == 3 else .5}"/>'))
    out.append(f'<g id="{gid}">{body}</g>')
    if gid == "dec":
        out.append(f'<g id="dec2">{dec2}</g>')
out.append("</svg>")
(HERE / "backbones.svg").write_text("\n".join(out))

# Three ways to forecast many series: an ochre box is a group of series that attend to each other
out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 300" font-size="16">']
modes = [("indep", "Independent", "each series alone", "every model",
          ["Sébastopol", "Rivoli", "Bastille", "Concorde"], [[0], [1], [2], [3]]),
         ("joint", "Multivariate", "you choose the groups", "t0, Toto, Timestral, TimesFM 3",
          ["Sébastopol N", "Sébastopol S", "Rivoli E", "Rivoli W"], [[0, 1], [2, 3]]),
         ("cross", "Cross-learning", "the whole batch is one group", "Chronos-2 and 3",
          ["Sébastopol", "Rivoli", "Bastille", "Concorde"], [[0, 1, 2, 3]])]
for k, (gid, name, note, models, rows, groups) in enumerate(modes):
    x0, top, rh, label_w, w = 15 + 320 * k, 82, 34, 92, 22
    body = (f'<text x="{x0}" y="28" fill="{PRIMARY}" font-weight="600" font-size="22">{name}</text>'
            f'<text x="{x0}" y="54" fill="{MUTED}" font-size="17">{note}</text>'
            f'<text x="{x0}" y="{top + 4 * rh + 50}" fill="{INK}" font-size="15">{models}</text>')
    for r, row in enumerate(rows):
        y = top + r * rh
        body += f'<text x="{x0}" y="{y + 18}" fill="{MUTED}" font-size="13">{row}</text>'
        body += "".join(f'<rect x="{x0 + label_w + j * (w + 3)}" y="{y + 4}" width="{w}" height="{rh - 12}" rx="3" fill="{PRIMARY}" fill-opacity=".75"/>' for j in range(6))
        body += "".join(f'<rect x="{x0 + label_w + j * (w + 3)}" y="{y + 4}" width="{w}" height="{rh - 12}" rx="3" fill="{TINT}" stroke="{ACCENT}"/>' for j in (6, 7))
    for g in groups:
        y0, y1 = top + g[0] * rh, top + (g[-1] + 1) * rh - 4
        body += f'<rect x="{x0 + label_w - 6}" y="{y0}" width="{8 * (w + 3) + 9}" height="{y1 - y0}" rx="6" fill="none" stroke="{ACCENT}" stroke-width="2.2"/>'
    out.append(f'<g id="{gid}">{body}</g>')
out.append(f'<text x="15" y="{82 + 4 * 34 + 82}" fill="{MUTED}" font-size="15">'
           f'<tspan fill="{ACCENT}" font-weight="600">box</tspan>: series that read each other inside the model. Green: context. Light: horizon.</text>')
out.append("</svg>")
(HERE / "multiseries.svg").write_text("\n".join(out))
