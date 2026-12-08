"""Classification foundation models over time, in the style of eeg_history.py: one marker per model, its area for the size,
its colour for how it is used (as in the survey timeline of Fang et al., 2026), the benchmarks in a lane below.

Run from this folder: python classif_timeline.py. Models and uses as on the survey figure, where a first arXiv
version could be found; sizes as in history.py, none drawn when the paper does not report a comparable one.
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from history import ACCENT, BLUE, INK, MUTED, PAPER, PRIMARY, RULE, area

OUT = Path(__file__).parent / "classif_timeline.svg"
USE = {"representation": BLUE, "fine-tuning": PRIMARY, "in context": ACCENT}
# (name, release, largest size or None when not reported, use); dates are the first arXiv versions
MODELS = [("GPT4TS", "2023-02", None, "fine-tuning"), ("NuTime", "2023-10", 2.5e6, "fine-tuning"),
          ("UniTS", "2024-02", 8.24e6, "fine-tuning"), ("MOMENT", "2024-02", 385e6, "representation"),
          ("Adapters", "2024-09", None, "fine-tuning"), ("FORMED", "2024-10", None, "fine-tuning"),
          ("LLMFew", "2025-01", None, "fine-tuning"), ("Mantis", "2025-02", 8e6, "representation"),
          ("TiViT", "2025-06", 257e6, "representation"), ("TiCT", "2025-11", 47e6, "in context"),
          ("UniShape", "2026-01", 3.1e6, "representation"), ("TIC-FM", "2026-01", None, "in context"),
          ("MantisV2", "2026-02", 4.2e6, "representation"), ("UTICA", "2026-03", None, "representation"),
          ("FEMBA Edge", "2026-03", None, "fine-tuning"), ("Chronicle", "2026-05", None, "representation"),
          ("GlucoFM", "2026-05", None, "representation"), ("RocketPFN", "2026-06", None, "in context"),
          ("TimEE", "2026-07", 4.5e6, "in context"), ("MASHT", "2026-07", None, "in context"),
          ("TSPFN", "2026-08", 7.3e6, "in context"), ("TS2TabPFN", "2026-08", None, "in context"),
          ("ChorusTIC", "2026-08", None, "in context")]
BENCH = [("survey benchmark (Fang et al.)", "2026-09", 0)]  # labelled on its left: it is the last date
BENCH_Y = [1.7]

fig, ax = plt.subplots(figsize=(14, 5.6), facecolor=PAPER)
ax.set_facecolor(PAPER)
# Rows filled greedily in date order: a model goes to the lowest row whose last label ends before it
ends = []
for name, date, size, use in MODELS:
    x = pd.Timestamp(date)
    s = area(size) if size else 45
    width = pd.Timedelta(days=30.4 * (s ** .5 / 2 + 6 + 7 * len(name)) / 15.5)  # label width, at about 15.5 pt per month
    row = next((r for r, end in enumerate(ends) if end < x - pd.Timedelta(days=20)), len(ends))
    if row == len(ends):
        ends.append(x + width)
    else:
        ends[row] = x + width
    y = 2.5 + .55 * row
    style = dict(color=USE[use], alpha=.8, edgecolor="none") if size else dict(facecolor="none", edgecolor=USE[use], linewidth=1.6)
    ax.scatter(x, y, s=s, marker="s", zorder=3, **style)
    ax.annotate(name, (x, y), xytext=(s ** .5 / 2 + 3, 0), textcoords="offset points", ha="left", va="center",
                fontsize=12, color=INK, zorder=4)
ax.text(pd.Timestamp("2022-12-01"), 2.5 + .55 * (len(ends) - 1) / 2, "models  ", ha="right", va="center", color=PRIMARY, fontsize=16, fontweight="bold")
ax.axhline(2.15, color=RULE, lw=.8)
ax.text(pd.Timestamp("2022-12-01"), BENCH_Y[0], "benchmarks  ", ha="right", va="center", color=ACCENT, fontsize=16, fontweight="bold")
ax.text(pd.Timestamp("2023-05-01"), BENCH_Y[0], "UCR and UEA archives (2018), used by every model", va="center", fontsize=12, color=ACCENT)
for name, date, row in BENCH:
    x = pd.Timestamp(date)
    ax.plot([x, x], [2.15, BENCH_Y[row]], color=ACCENT, lw=.8, alpha=.6)
    ax.scatter(x, BENCH_Y[row], s=40, marker="s", color=ACCENT, zorder=3)
    ax.annotate(name, (x, BENCH_Y[row]), xytext=(-7, 0), textcoords="offset points", ha="right", va="center", fontsize=12,
                color=ACCENT, fontweight="bold")
# Uses and sizes, as keys under the axis
key = fig.add_axes([.13, .01, .86, .08])
key.set_xlim(0, 10)
key.set_ylim(-1.8, 1.8)
key.axis("off")
for k, (use, colour) in enumerate(USE.items()):
    key.scatter(.2 + 1.7 * k, 0, s=60, marker="s", color=colour, alpha=.8)
    key.text(.35 + 1.7 * k, 0, use, va="center", color=MUTED, fontsize=13)
key.scatter(5.3, 0, s=45, marker="s", facecolor="none", edgecolor=MUTED, linewidth=1.6)
key.text(5.45, 0, "size not reported", va="center", color=MUTED, fontsize=13)
key.text(8.1, 0, "parameters", ha="right", va="center", color=MUTED, fontsize=13)
for k, size in enumerate([10e6, 100e6]):  # no classification model reaches 1B
    key.scatter(8.4 + .8 * k, 0, s=area(size), marker="s", facecolor="none", edgecolor=MUTED, clip_on=False)
    key.text(8.4 + .8 * k + .25, 0, ["10M", "100M"][k], va="center", color=MUTED, fontsize=13)
ax.set_xlim(pd.Timestamp("2022-12-01"), pd.Timestamp("2027-07-01"))
ax.set_ylim(1.35, 2.5 + .55 * len(ends))
ax.set_yticks([])
years = pd.date_range("2024-01-01", "2026-01-01", freq="YS")
ax.set_xticks(years, [d.year for d in years])
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(RULE)
ax.tick_params(colors=MUTED, length=0)
fig.subplots_adjust(left=.13, right=.99, top=.98, bottom=.22)
fig.savefig(OUT, facecolor=PAPER)
OUT.write_text(re.sub(r"font-family: [^;\"]*", "font-family: sans-serif", OUT.read_text()))
