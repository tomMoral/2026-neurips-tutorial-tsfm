"""Parameter counts of forecasting foundation models, one row per model by release date.

Run from this folder: python model_sizes.py. Sizes from notes/model_cards.md and notes/REVIEW.md
of the tutorial repo; a single value where only one size is known.
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt

PRIMARY, ACCENT, MUTED, RULE, PAPER, INK = "#1f6f50", "#a8680f", "#716b5e", "#c4b89a", "#f5f0e4", "#24221d"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 17, "svg.fonttype": "none"})

# (name, release, smallest, largest, Paris)
MODELS = [
    ("TimesFM 1", "2023-10", 17e6, 200e6, False),
    ("Moirai", "2024-02", 14e6, 311e6, False),
    ("Chronos", "2024-03", 8e6, 710e6, False),
    ("Time-MoE", "2024-09", 50e6, 2.4e9, False),
    ("Chronos-Bolt", "2024-11", 9e6, 205e6, False),
    ("Sundial", "2025-02", 128e6, 128e6, False),
    ("TiRex", "2025-05", 35e6, 35e6, False),
    ("Toto", "2025-05", 151e6, 151e6, False),
    ("TimesFM 2.5", "2025-09", 200e6, 200e6, False),
    ("Chronos-2", "2025-10", 120e6, 120e6, False),
    ("Xihe", "2025-10", 9.5e6, 1.5e9, False),
    ("Moirai 2.0", "2025-11", 11.4e6, 305e6, False),
    ("Toto 2.0", "2026-05", 4e6, 2.5e9, False),
    ("TiRex-2", "2026-07", 82.5e6, 82.5e6, False),
    ("TimesFM 3", "2026-08", 330e6, 330e6, False),
    ("t0", "2026-09", 102e6, 256e6, True),
    ("Timestral", "2026-10", 5e6, 209e6, True),
    ("Chronos-3", "2026-12", 25e6, 1.5e9, False),
]
# Language models for scale: dense size, or active to total parameters for mixtures of experts
LLMS = [
    ("GPT-3", "2020-05", 175e9, 175e9),
    ("Llama 4 Maverick", "2025-04", 17e9, 400e9),
    ("GLM-5.1", "2026", 40e9, 754e9),
    ("Muse Spark Open", "2026-10", 42e9, 816e9),
]

fig, ax = plt.subplots(figsize=(11, 6), facecolor=PAPER)
ax.set_facecolor(PAPER)
for i, (name, date, lo, hi, paris) in enumerate(MODELS):
    colour = ACCENT if paris else PRIMARY
    y = len(MODELS) - 1 - i
    ax.plot([lo, hi], [y, y], color=colour, lw=5, solid_capstyle="round", alpha=.85)
    ax.plot([lo, hi], [y, y], "o", color=colour, ms=6)
    ax.text(hi * 1.6, y, date[:4], va="center", color=MUTED, fontsize=14)
# LLM rows below the forecasters, past a gap
for i, (name, date, lo, hi) in enumerate(LLMS):
    y = -2 - i
    ax.plot([lo, hi], [y, y], color=MUTED, lw=5, solid_capstyle="round", alpha=.6)
    ax.plot([lo, hi], [y, y], "o", color=MUTED, ms=6)
    if lo < hi:
        ax.text(lo / 1.6, y, "active", ha="right", va="center", color=MUTED, fontsize=11)
ax.axhline(-1, color=RULE, lw=1)
names = [m[0] for m in MODELS][::-1] + [m[0] for m in LLMS]
ax.set_yticks(list(range(len(MODELS))) + [-2 - i for i in range(len(LLMS))], names)
for tick, colour in zip(ax.get_yticklabels(), [ACCENT if m[4] else INK for m in MODELS[::-1]] + [MUTED] * len(LLMS)):
    tick.set_color(colour)
ax.set_xscale("log")
ax.set_xlim(1e6, 1e12)
ax.set_xticks([1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12], ["1M", "10M", "100M", "1B", "10B", "100B", "1T"])
ax.set_xlabel("parameters: smallest to largest size, active to total for LLMs", color=MUTED)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(RULE)
ax.tick_params(colors=MUTED, length=0)
ax.grid(axis="x", color=RULE, lw=.6, alpha=.6)
fig.tight_layout()
out = Path(__file__).parent / "model_sizes.svg"
fig.savefig(out, facecolor=PAPER)
# Generic family only, so the deck font applies once the SVG is inlined
out.write_text(re.sub(r"font-family: [^;\"]*", "font-family: sans-serif", out.read_text()))
