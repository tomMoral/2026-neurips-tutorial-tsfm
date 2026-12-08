"""EEG foundation models over time, in the style of history.py: one marker per model, its area for the size,
its height for the hours of pretraining EEG. Benchmarks by third parties in a lane below.

Run from this folder: python eeg_history.py. Writes eeg_history.svg (with the benchmarks, timeline slide) and
eeg_history_models.svg (without, model scaling slide).
Release dates and sizes as in history.py (largest released size); NeuroLM 1.7B (XL). Hours from
slides/review/1-methods.md: CBraMod, CSBrain and CodeBrain give the largest run of their scaling study ("up to");
models whose hours are not in the review sit on the "not reported" row. Benchmark dates as on the beamer timeline.
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PRIMARY, ACCENT, MUTED, RULE, PAPER, INK, BLUE = "#1f6f50", "#a8680f", "#716b5e", "#c4b89a", "#f5f0e4", "#24221d", "#4f7f99"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 15, "svg.fonttype": "none"})
HERE = Path(__file__).parent

# (name, release, largest size, pretraining hours or None, label offset in points)
MODELS = [("BIOT", "2023-05", 3.2e6, None, (8, 0)), ("LaBraM", "2024-05", 369e6, 2.5e3, (14, 0)),
          ("NeuroLM", "2024-09", 1.7e9, 25e3, (26, 0)), ("EEGPT", "2024-12", 25e6, None, (-8, 0)),
          ("CBraMod", "2024-12", 4e6, 9e3, (-8, 0)), ("FEMBA", "2025-02", 386e6, None, (14, 0)),
          ("CodeBrain", "2025-06", 15.2e6, 9e3, (8, 9)), ("CSBrain", "2025-06", 4.9e6, 9e3, (8, -9)),
          ("REVE", "2025-10", 408e6, 60e3, (14, 0)), ("LUNA", "2025-10", 311e6, 21e3, (14, 0)),
          ("ZUNA", "2026-02", 382e6, None, (-14, 0)), ("LuMamba", "2026-03", 4.6e6, None, (6, 12)),
          ("ST-EEGFormer", "2026-04", 302e6, None, (16, -6))]
RECURRENT = {"FEMBA", "LuMamba"}
BENCH = [("EEG-FM-Bench", "2025-08", 0), ("EEG-Bench", "2025-12", 1), ("EEG-FM-Compass", "2026-01", 2),
         ("NeuralBench", "2026-05", 0), ("OmniEEG-Bench", "2026-06", 1), ("OpenEEG-Bench", "2026-09", 2)]
NONE = 2.45  # height of the "not reported" row, under log10(1000 h) = 3
BENCH_Y = [1.85, 1.55, 1.25]


def area(size):
    return 40 * (size / 1e6) ** .5


def draw(path, benchmarks):
    fig, ax = plt.subplots(figsize=(14, 5.2 if benchmarks else 4.3), facecolor=PAPER)
    ax.set_facecolor(PAPER)
    for e, lab in [(3, "1k h"), (4, "10k h"), (5, "100k h")]:
        ax.axhline(e, color=RULE, lw=.6, ls=":", zorder=1)
        ax.text(pd.Timestamp("2023-03-01"), e, lab + "  ", ha="right", va="center", color=ACCENT, fontsize=13)
    ax.text(pd.Timestamp("2023-03-01"), NONE, "not reported  ", ha="right", va="center", color=MUTED, fontsize=13)
    ax.axhline(2.72, color=RULE, lw=.8)
    for name, date, size, hours, (dx, dy) in MODELS:
        x, y = pd.Timestamp(date), np.log10(hours) if hours else NONE
        ax.scatter(x, y, s=area(size), color=BLUE, marker="D" if name in RECURRENT else "^", alpha=.75,
                   edgecolor="none", zorder=3)
        ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", ha="right" if dx < 0 else "left",
                    va="center", fontsize=12, color=INK, zorder=4)
    if benchmarks:
        ax.axhline(2.15, color=RULE, lw=.8)
        ax.text(pd.Timestamp("2023-03-01"), BENCH_Y[1], "benchmarks  ", ha="right", va="center", color=ACCENT,
                fontsize=16, fontweight="bold")
        for name, date, row in BENCH:
            x = pd.Timestamp(date)
            ax.plot([x, x], [2.15, BENCH_Y[row]], color=ACCENT, lw=.8, alpha=.6)
            ax.scatter(x, BENCH_Y[row], s=40, marker="s", color=ACCENT, zorder=3)
            ax.annotate(name, (x, BENCH_Y[row]), xytext=(7, 0), textcoords="offset points", va="center",
                        fontsize=12, color=ACCENT, fontweight="bold")
    # Size scale, as in history.py
    key = fig.add_axes([.69, .01, .3, .08])
    key.set_xlim(-.6, 3.4)
    key.set_ylim(-1.8, 1.8)
    key.axis("off")
    key.text(-.6, 0, "parameters", ha="right", va="center", color=MUTED, fontsize=13)
    for k, size in enumerate([10e6, 100e6, 1e9]):
        key.scatter(k * 1.2 + .3, 0, s=area(size), facecolor="none", edgecolor=MUTED, clip_on=False)
        key.text(k * 1.2 + .3 + .35, 0, ["10M", "100M", "1B"][k], va="center", color=MUTED, fontsize=13)
    ax.set_xlim(pd.Timestamp("2023-03-01"), pd.Timestamp("2027-03-01"))
    ax.set_ylim(1.05 if benchmarks else 2.2, 5.15)
    ax.set_yticks([])
    years = pd.date_range("2024-01-01", "2026-01-01", freq="YS")
    ax.set_xticks(years, [d.year for d in years])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.tick_params(colors=MUTED, length=0)
    fig.text(.015, .62 if benchmarks else .6, "pretraining EEG", rotation=90, ha="left", va="center", color=ACCENT, fontsize=14)
    fig.subplots_adjust(left=.13, right=.99, top=.98, bottom=.2 if benchmarks else .23)
    fig.savefig(path, facecolor=PAPER)
    path.write_text(re.sub(r"font-family: [^;\"]*", "font-family: sans-serif", path.read_text()))
    plt.close(fig)


draw(HERE / "eeg_history.svg", benchmarks=True)
draw(HERE / "eeg_history_models.svg", benchmarks=False)
