"""Patch size against accuracy (Yehya et al., arXiv 2611.02750, Fig. heatmap: MASE on held-out KernelSynth series)
and against compute (tokens of a context, attention pairs, decoder passes over the horizon).

Run from this folder: python patch_tradeoff.py. Inlined by @svg: the two panels, groups acc and cost, are its steps.
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from history import ACCENT, BLUE, INK, MUTED, PAPER, PRIMARY, RULE

plt.rcParams["svg.hashsalt"] = "patch"
OUT = Path(__file__).parent / "patch_tradeoff.svg"
H = 128  # the horizon shown, a row of the heatmap
ENC = {8: .76, 16: .79, 32: .85, 64: .94}
DEC = {16: 1.13, 32: .97, 64: .89, 128: .90, 256: 1.06}
L = 2048  # context length for the compute panel

fig, (acc, cost) = plt.subplots(2, 1, figsize=(6.6, 4.3), height_ratios=[2.2, 1], sharex=True, facecolor=PAPER)
for ax in (acc, cost):
    ax.set_facecolor(PAPER)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(RULE)
    ax.tick_params(colors=MUTED)
# each label where its curve is clear of the other: the encoder at its end, the decoder at its start
for name, data, colour, at, offset in [("encoder", ENC, BLUE, -1, (8, 4)), ("decoder", DEC, PRIMARY, 0, (10, 0))]:
    p, m = np.array(list(data)), np.array(list(data.values()))
    acc.plot(p, m, "o-", color=colour, lw=2.4, ms=7)
    best = p[m.argmin()]
    acc.plot(best, m.min(), "*", ms=18, color=ACCENT, zorder=4)
    acc.annotate(name, (p[at], m[at]), xytext=offset, textcoords="offset points", va="center", color=colour, fontsize=15, fontweight="bold")
acc.set_ylabel(f"MASE, horizon {H}", color=MUTED)
acc.set_xscale("log", base=2)
acc.set_xticks([8, 16, 32, 64, 128, 256], ["8", "16", "32", "64", "128", "256"])
acc.set_xlim(6.5, 420)
acc.tick_params(labelbottom=True)  # the accuracy panel shows alone first
# Compute: attention pairs over a 2048-step context, relative to patch 256
p = np.array([8, 16, 32, 64, 128, 256])
cost.bar(p, (L / p) ** 2 / (L / 256) ** 2, width=p * .45, color=MUTED, alpha=.55)
cost.set_yscale("log")
cost.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
cost.set_ylabel("attention cost", color=MUTED)
cost.set_xlabel("patch size (steps per token)", color=MUTED)
cost.text(300, 200, "cost ∝ N²,\nN tokens = L / P:\nhalving the patch\nquadruples the cost", fontsize=13, color=INK, va="center")
acc.set_gid("acc")
cost.set_gid("cost")
fig.subplots_adjust(left=.15, right=.72, top=.97, bottom=.13, hspace=.32)
fig.savefig(OUT, facecolor=PAPER)
OUT.write_text(re.sub(r"font-family: [^;\"]*", "font-family: sans-serif", OUT.read_text()))
