"""Forecasting foundation models above the time axis (area for the size, as in history.py), their benchmarks below.

Run from this folder: python forecast_timeline.py. Benchmark dates are the first arXiv versions.
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from history import ACCENT, FORECAST, INK, MUTED, PAPER, PRIMARY, RECURRENT, ROWS, area

OUT = Path(__file__).parent / "forecast_timeline.svg"
BENCHMARKS = [("ProbTS", "2023-10", 0), ("GIFT-Eval", "2024-10", 0), ("BOOM", "2025-05", 1), ("fev-bench", "2025-09", 0),
              ("TS-Arena", "2025-12", 2), ("TIME", "2026-02", 1), ("FETS", "2026-04", 0), ("EnergyBench", "2026-11", 2)]

fig, ax = plt.subplots(figsize=(14, 4.6), facecolor=PAPER)
ax.set_facecolor(PAPER)
for (name, date, size), row in zip(FORECAST, ROWS):
    x, y = pd.Timestamp(date), 1 + .5 * row
    ax.scatter(x, y, s=area(size), color=PRIMARY, marker="D" if name in RECURRENT else "o", alpha=.75, edgecolor="none", zorder=3)
    ax.annotate(name, (x, y), xytext=(area(size) ** .5 / 2 + 3, 0), textcoords="offset points", ha="left", va="center", fontsize=12, color=INK)
for name, date, level in BENCHMARKS:
    x, y = pd.Timestamp(date), -.35 - .38 * level
    ax.plot([x, x], [0, y], color=ACCENT, alpha=.5, lw=1)
    ax.text(x, y - .05, name, ha="center", va="top", fontsize=13, color=ACCENT, fontweight="bold")
ax.axhspan(-.12, .12, color="#e8e0cb", zorder=0)
for year in (2024, 2025, 2026):
    ax.text(pd.Timestamp(f"{year}-07-01"), 0, str(year), ha="center", va="center", fontsize=13, color=MUTED, fontweight="bold")
ax.text(pd.Timestamp("2023-06-01"), 2, "models", ha="right", va="center", color=PRIMARY, fontsize=15, fontstyle="italic")
ax.text(pd.Timestamp("2023-06-01"), -1, "benchmarks", ha="right", va="center", color=ACCENT, fontsize=15, fontstyle="italic")
# Size scale on the top left, where the timeline is empty
for k, size in enumerate([10e6, 100e6, 1e9]):
    x = pd.Timestamp("2023-10-01") + pd.DateOffset(months=4 * k)
    ax.scatter(x, 3.35, s=area(size), facecolor="none", edgecolor=MUTED)
    ax.text(x + pd.DateOffset(months=1), 3.35, ["10M", "100M", "1B"][k], va="center", color=MUTED, fontsize=12)
ax.scatter(pd.Timestamp("2025-03-01"), 3.35, s=60, marker="D", color=MUTED, alpha=.75)
ax.text(pd.Timestamp("2025-04-01"), 3.35, "recurrent or state space", va="center", color=MUTED, fontsize=12)
ax.set_xlim(pd.Timestamp("2023-06-01"), pd.Timestamp("2027-04-15"))
ax.set_ylim(-1.5, 3.8)
ax.axis("off")
fig.subplots_adjust(left=.1, right=.99, top=.99, bottom=.01)
plt.rcParams.update({"svg.fonttype": "none"})
fig.savefig(OUT, facecolor=PAPER)
OUT.write_text(re.sub(r"font-family: [^;\"]*", "font-family: sans-serif", OUT.read_text()))
