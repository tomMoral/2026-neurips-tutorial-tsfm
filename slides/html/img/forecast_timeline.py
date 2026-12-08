"""Forecasting foundation models over time, in the style of eeg_history.py: one marker per model, its area for the size,
the benchmarks in a lane below.

Run from this folder: python forecast_timeline.py. Models, dates, sizes and rows as in history.py; benchmark dates are
their first arXiv versions (CREF: NeurIPS 2026).
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from history import ACCENT, FORECAST, INK, MUTED, PAPER, PRIMARY, RECURRENT, ROWS, RULE, area

OUT = Path(__file__).parent / "forecast_timeline.svg"
BENCH = [("ProbTS", "2023-10", 0), ("GIFT-Eval", "2024-10", 0), ("BOOM", "2025-05", 1), ("fev-bench", "2025-09", 0),
         ("TS-Arena", "2025-12", 2), ("TIME", "2026-02", 1), ("FETS", "2026-04", 0), ("EnergyBench", "2026-11", 2), ("CREF", "2026-12", 0)]
BENCH_Y = [1.85, 1.55, 1.25]

fig, ax = plt.subplots(figsize=(14, 5.2), facecolor=PAPER)
ax.set_facecolor(PAPER)
for (name, date, size), row in zip(FORECAST, ROWS):
    x, y = pd.Timestamp(date), 2.45 + .62 * row
    ax.scatter(x, y, s=area(size), color=PRIMARY, marker="D" if name in RECURRENT else "o", alpha=.75, edgecolor="none", zorder=3)
    ax.annotate(name, (x, y), xytext=(area(size) ** .5 / 2 + 3, 0), textcoords="offset points", ha="left", va="center",
                fontsize=12, color=INK, zorder=4)
ax.text(pd.Timestamp("2023-03-01"), 3.7, "models  ", ha="right", va="center", color=PRIMARY, fontsize=16, fontweight="bold")
ax.axhline(2.15, color=RULE, lw=.8)
ax.text(pd.Timestamp("2023-03-01"), BENCH_Y[1], "benchmarks  ", ha="right", va="center", color=ACCENT, fontsize=16, fontweight="bold")
for name, date, row in BENCH:
    x = pd.Timestamp(date)
    ax.plot([x, x], [2.15, BENCH_Y[row]], color=ACCENT, lw=.8, alpha=.6)
    ax.scatter(x, BENCH_Y[row], s=40, marker="s", color=ACCENT, zorder=3)
    ax.annotate(name, (x, BENCH_Y[row]), xytext=(7, 0), textcoords="offset points", va="center", fontsize=12,
                color=ACCENT, fontweight="bold")
# Size scale, as in history.py
key = fig.add_axes([.69, .01, .3, .08])
key.set_xlim(-.6, 3.4)
key.set_ylim(-1.8, 1.8)
key.axis("off")
key.text(-.6, 0, "parameters", ha="right", va="center", color=MUTED, fontsize=13)
key.scatter(-3.9, 0, s=60, marker="D", color=MUTED, alpha=.75, clip_on=False)
key.text(-3.6, 0, "recurrent or state space", va="center", color=MUTED, fontsize=13)
for k, size in enumerate([10e6, 100e6, 1e9]):
    key.scatter(k * 1.2 + .3, 0, s=area(size), facecolor="none", edgecolor=MUTED, clip_on=False)
    key.text(k * 1.2 + .3 + .35, 0, ["10M", "100M", "1B"][k], va="center", color=MUTED, fontsize=13)
ax.set_xlim(pd.Timestamp("2023-03-01"), pd.Timestamp("2027-07-01"))
ax.set_ylim(1.05, 5.15)
ax.set_yticks([])
years = pd.date_range("2024-01-01", "2026-01-01", freq="YS")
ax.set_xticks(years, [d.year for d in years])
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(RULE)
ax.tick_params(colors=MUTED, length=0)
fig.subplots_adjust(left=.13, right=.99, top=.98, bottom=.2)
fig.savefig(OUT, facecolor=PAPER)
OUT.write_text(re.sub(r"font-family: [^;\"]*", "font-family: sans-serif", OUT.read_text()))
