"""The softplus of the quantile heads: always positive, so each level adds a positive step to the one below.

Run from this folder: python softplus.py.
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt

from deckfont import with_deck_font
import numpy as np

from history import ACCENT, INK, MUTED, PAPER, RULE

plt.rcParams["svg.hashsalt"] = "softplus"
OUT = Path(__file__).parent / "softplus.svg"
z = np.linspace(-4, 4, 200)
fig, ax = plt.subplots(figsize=(4.6, 2.4), facecolor=PAPER)
ax.set_facecolor(PAPER)
ax.plot(z, np.log1p(np.exp(z)), color=ACCENT, lw=2.4)
ax.axhline(0, color=RULE, lw=1)
ax.text(-4, 5.2, "softplus(z) = log(1 + exp(z)) > 0", color=INK, fontsize=17, va="top")
ax.set_xlabel("z", color=MUTED, fontstyle="italic", fontsize=14)
ax.set_ylim(-.3, 5.3)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(RULE)
ax.tick_params(colors=MUTED, labelsize=13)
fig.tight_layout()
fig.savefig(OUT, facecolor=PAPER)
OUT.write_text(with_deck_font(OUT.read_text()))
