"""Figure of the open challenges of Part 1: on public-holiday weeks the error rises, which the average hides.

Run from this folder: python challenge_figs.py. MASE of notebook 01, section 10, Bd Sébastopol, 2048 hours of context.
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from history import ACCENT, INK, MUTED, PAPER, PRIMARY, RULE

OUT = Path(__file__).parent / "challenge_holidays.svg"
# model: (weeks without a holiday, weeks with a public holiday)
MASE = {"Chronos-2": (.86, 1.02), "Chronos-3": (.82, 1.02), "TabICL\n+ calendar": (.99, 1.02), "TiRex-2": (.90, .98),
        "TimesFM 3": (.82, .95), "Timestral": (.84, .98), "t0": (.83, 1.06)}

fig, ax = plt.subplots(figsize=(10, 3.6), facecolor=PAPER)
ax.set_facecolor(PAPER)
x = np.arange(len(MASE))
normal, holiday = np.array(list(MASE.values())).T
ax.bar(x - .2, normal, .38, color=PRIMARY, alpha=.8, label="weeks without a holiday")
ax.bar(x + .2, holiday, .38, color=ACCENT, alpha=.85, label="weeks with a public holiday")
ax.axhline(1, color=INK, lw=1, ls="--")
ax.text(len(MASE) - .45, 1.015, "seasonal naive", ha="right", va="bottom", color=INK, fontsize=12)
ax.set_xticks(x, list(MASE), fontsize=12)
ax.set_ylim(.6, 1.12)
ax.set_ylabel("MASE", color=MUTED)
ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=12)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(RULE)
ax.tick_params(colors=MUTED)
fig.tight_layout()
fig.savefig(OUT, facecolor=PAPER)
OUT.write_text(re.sub(r"font-family: [^;\"]*", "font-family: sans-serif", OUT.read_text()))
