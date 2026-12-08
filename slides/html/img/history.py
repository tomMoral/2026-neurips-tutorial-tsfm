"""Time series foundation models since 2023: one marker per model, its shape for the task, its area for the size.

Run from this folder: python history.py. Forecasting sizes as in model_sizes.py; classification and EEG sizes
from their papers (UniTS, TiViT, TiCT, UniShape and TSPFN as listed by the survey of Fang et al., 2026), NuTime from its released checkpoint (encoder only), EEGPT from the braindecode models table,
ZUNA and ST-EEGFormer from their released weights. The largest released size of each model.
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PRIMARY, ACCENT, MUTED, RULE, PAPER, INK, BLUE = "#1f6f50", "#a8680f", "#716b5e", "#c4b89a", "#f5f0e4", "#24221d", "#4f7f99"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 15, "svg.fonttype": "none"})
OUT = Path(__file__).parent / "history.svg"

# (name, release, largest size); forecasting from model_sizes.py
FORECAST = [("TimesFM", "2023-10", 200e6), ("Moirai", "2024-02", 311e6), ("Chronos", "2024-03", 710e6),
            ("Time-MoE", "2024-09", 2.4e9), ("Mamba4Cast", "2024-10", 27e6), ("Chronos-Bolt", "2024-11", 205e6),
            ("Sundial", "2025-02", 128e6), ("TiRex", "2025-05", 35e6), ("Toto", "2025-05", 151e6), ("FlowState", "2025-08", 18.6e6),
            ("TimesFM 2.5", "2025-09", 200e6), ("Chronos-2", "2025-10", 120e6), ("TempoPFN", "2025-10", 40e6),
            ("Moirai 2.0", "2025-11", 305e6), ("Toto 2.0", "2026-05", 2.5e9), ("TiRex-2", "2026-07", 82.5e6),
            ("TimesFM 3", "2026-08", 330e6), ("t0", "2026-09", 256e6), ("Timestral", "2026-10", 209e6), ("Chronos-3", "2026-12", 1.5e9)]
# Recurrent and state-space models, drawn as diamonds
RECURRENT = {"Mamba4Cast", "TiRex", "FlowState", "TempoPFN", "TiRex-2", "FEMBA", "LuMamba"}
CLASSIF = [("NuTime", "2023-10", 2.5e6), ("MOMENT", "2024-02", 385e6), ("UniTS", "2024-02", 8.24e6), ("Mantis", "2025-02", 8e6),
           ("TiViT", "2025-06", 257e6), ("TiCT", "2025-11", 47e6), ("UniShape", "2026-01", 3.1e6), ("MantisV2", "2026-02", 4.2e6),
           ("TimEE", "2026-07", 4.5e6), ("TSPFN", "2026-08", 7.3e6)]
EEG = [("BIOT", "2023-05", 3.2e6), ("LaBraM", "2024-05", 369e6), ("EEGPT", "2024-12", 25e6), ("CBraMod", "2024-12", 4e6),
       ("FEMBA", "2025-02", 386e6), ("CodeBrain", "2025-06", 15.2e6), ("CSBrain", "2025-06", 4.9e6), ("REVE", "2025-10", 408e6),
       ("LUNA", "2025-10", 311e6), ("ZUNA", "2026-02", 382e6), ("LuMamba", "2026-03", 4.6e6), ("ST-EEGFormer", "2026-04", 302e6)]
# Row of each forecasting model, set by hand so that no label runs into the next marker
ROWS = [0, 1, 2, 0, 3, 1, 2, 0, 3, 4, 2, 0, 3, 1, 2, 0, 1, 3, 4, 2]
CLASSIF_ROWS = [0, 2, 0, 1, 2, 0, 1, 2, 0, 1]
EEG_ROWS = [0, 0, 1, 0, 2, 1, 0, 2, 3, 0, 3, 1]
LANES = [("Forecasting", FORECAST, PRIMARY, "o", [[3.6, 3.15, 2.7, 2.25, 1.8][r] for r in ROWS]),
         ("Classification", CLASSIF, ACCENT, "s", [[1.48, 1.2, .92][r] for r in CLASSIF_ROWS]), ("EEG", EEG, BLUE, "^", [[.55, .1, -.35, -.8][r] for r in EEG_ROWS])]


def area(size):
    return 40 * (size / 1e6) ** .5


def main():
    fig, ax = plt.subplots(figsize=(14, 5.6), facecolor=PAPER)
    ax.set_facecolor(PAPER)
    for lane, models, colour, marker, levels in LANES:
        for k, (name, date, size) in enumerate(models):
            x, y = pd.Timestamp(date), levels[k]
            ax.scatter(x, y, s=area(size), color=colour, marker="D" if name in RECURRENT else marker, alpha=.75, edgecolor="none", zorder=3)
            ax.annotate(name, (x, y), xytext=(area(size) ** .5 / 2 + 3, 0), textcoords="offset points", ha="left", va="center",
                        fontsize=12, color=INK)
        ax.text(pd.Timestamp("2023-03-01"), sum(set(levels)) / len(set(levels)), lane, ha="right", va="center",
                color=colour, fontsize=16, fontweight="bold")
    # Size scale under the time axis on the right, in its own axes
    key = fig.add_axes([.69, .01, .3, .1])
    key.set_xlim(-.6, 3.4)
    key.set_ylim(-1, 1)
    key.axis("off")
    key.text(-.6, 0, "parameters", ha="right", va="center", color=MUTED, fontsize=13)
    key.scatter(-3.9, 0, s=60, marker="D", color=MUTED, alpha=.75, clip_on=False)
    key.text(-3.6, 0, "recurrent or state space", va="center", color=MUTED, fontsize=13)
    for k, size in enumerate([10e6, 100e6, 1e9]):
        key.scatter(k * 1.2 + .3, 0, s=area(size), facecolor="none", edgecolor=MUTED)
        key.text(k * 1.2 + .3 + .35, 0, ["10M", "100M", "1B"][k], va="center", color=MUTED, fontsize=13)
    ax.axhline(1.65, color=RULE, lw=.8)
    ax.axhline(.75, color=RULE, lw=.8)
    ax.set_xlim(pd.Timestamp("2023-03-01"), pd.Timestamp("2027-06-15"))
    ax.set_ylim(-1.05, 4.05)
    ax.set_yticks([])
    years = pd.date_range("2024-01-01", "2026-01-01", freq="YS")
    ax.set_xticks(years, [d.year for d in years])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.tick_params(colors=MUTED, length=0)
    fig.subplots_adjust(left=.1, right=.99, top=.98, bottom=.2)
    fig.savefig(OUT, facecolor=PAPER)
    OUT.write_text(re.sub(r"font-family: [^;\"]*", "font-family: sans-serif", OUT.read_text()))


if __name__ == "__main__":
    main()
