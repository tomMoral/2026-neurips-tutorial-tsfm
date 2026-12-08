"""Sleep staging: a whole night of EEG coloured by stage, and a 30 s zoom on one epoch of each stage.

Run from this folder: python eeg_sleep_night.py. Writes eeg/sleep_night.svg.
Sleep-EDF, subject 0, channel Fpz-Cz, the same night as the beamer figure (slides/fig/eeg1_challenges).
The night is drawn as the min-max envelope of each 10 s, so that the SVG stays small.
"""
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import tsfm_utils as tu  # noqa: E402

INK, MUTED, RULE, PAPER = "#24221d", "#716b5e", "#c4b89a", "#f5f0e4"
COLOR = {"W": "#a8680f", "N1": "#d0a85c", "N2": "#4f7f99", "N3": "#1f6f50", "REM": "#8a4f9e"}
LABEL = {"W": "alpha (8-12 Hz)", "N1": "slower theta", "N2": "spindles (12-15 Hz)", "N3": "large slow waves",
         "REM": "theta, eye movements"}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 13, "svg.fonttype": "none"})
OUT = Path(__file__).parent / "eeg" / "sleep_night.svg"
HOURS = 8

X, y, _ = tu.load_sleep_data(subjects=[0])
sig = X[:, 0]  # Fpz-Cz, consecutive 30 s epochs of the night
stages = tu.SLEEP_STAGES
# 8 hours starting 15 min before the first sleep epoch
first = np.flatnonzero(y != stages.index("W"))[0]
start = max(first - 30, 0)
keep = np.arange(start, min(start + HOURS * 120, len(y)))
clean = np.abs(X).max((1, 2)) < 150

# One clear epoch per stage, as in the beamer figure: 90th percentile of the band power ratio of the stage
freqs, psd = welch(sig, fs=100, nperseg=400, axis=-1)


def ratio(lo, hi):
    return psd[:, (freqs >= lo) & (freqs < hi)].sum(-1) / psd[:, (freqs >= .5) & (freqs < 30)].sum(-1)


marker = {"W": ratio(8, 12), "N1": ratio(4, 8), "N2": ratio(12, 15), "N3": ratio(.5, 2), "REM": ratio(4, 8)}
example = {}
for k, s in enumerate(stages):
    cand = keep[(y[keep] == k) & clean[keep]]
    example[s] = cand[np.argsort(marker[s][cand])[int(.9 * (len(cand) - 1))]]

fig = plt.figure(figsize=(12, 5.2), facecolor=PAPER)
grid = fig.add_gridspec(2, 5, height_ratios=[1, 1.15], hspace=.55, wspace=.12, left=.05, right=.99, top=.9, bottom=.1)
night = fig.add_subplot(grid[0, :])
night.set_facecolor(PAPER)
# Envelope per 10 s, coloured by the stage of its epoch
for e in keep:
    t0 = (e - start) * 30 / 3600
    chunks = sig[e].reshape(3, 1000)
    for j, c in enumerate(chunks):
        x = t0 + (j + .5) * 10 / 3600
        night.plot([x, x], [c.min(), c.max()], color=COLOR[stages[y[e]]], lw=.9, solid_capstyle="butt")
night.set_xlim(0, len(keep) * 30 / 3600)
night.set_ylim(-160, 160)
night.set_yticks([])
n_hours = int(len(keep) * 30 / 3600)
night.set_xticks(range(n_hours + 1), [f"{h} h" for h in range(n_hours + 1)])
for side in ("top", "right", "left"):
    night.spines[side].set_visible(False)
night.spines["bottom"].set_color(RULE)
night.tick_params(colors=MUTED, length=0)
night.set_title(f"one night of EEG (Fpz-Cz), {len(keep)} windows of 30 s, and one window of each stage", loc="left", color=MUTED, fontsize=13)
for k, s in enumerate(stages):
    fig.text(.99 - .065 * (len(stages) - 1 - k), .955, s, color=COLOR[s], fontsize=14, fontweight="bold", ha="right")

t = np.arange(3000) / 100
arrows = []
for k, s in enumerate(sorted(stages, key=lambda s: example[s])):  # panels in time order: arrows do not cross
    ax = fig.add_subplot(grid[1, k])
    ax.set_facecolor(PAPER)
    e = example[s]
    ax.plot(t, sig[e], color=COLOR[s], lw=.5)
    ax.set_xlim(0, 30)
    ax.set_ylim(-120, 120)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color(COLOR[s])
        side.set_linewidth(1.2)
    ax.set_title(s, color=COLOR[s], fontsize=15, fontweight="bold", pad=4)
    ax.text(.5, -.1, LABEL[s], transform=ax.transAxes, ha="center", va="top", color=INK, fontsize=12)
    # small arrow from the epoch in the night to its zoom
    xe = (e - start + .5) * 30 / 3600
    night.plot([xe], [-150], marker="v", color=COLOR[s], ms=6, clip_on=False)
    arrows.append((xe, ax, s))
# arrows in figure coordinates, once the layout is fixed
fig.canvas.draw()
to_fig = fig.transFigure.inverted()
for xe, ax, s in arrows:
    a = to_fig.transform(night.transData.transform((xe, -168)))
    b = to_fig.transform(ax.transAxes.transform((.5, 1.17)))
    fig.add_artist(FancyArrowPatch(a, b, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=12,
                                   color=COLOR[s], lw=1.2, alpha=.85))

fig.savefig(OUT, facecolor=PAPER)
OUT.write_text(re.sub(r"font-family: [^;\"]*", "font-family: sans-serif", OUT.read_text()))
print("examples (epoch, hour):", {s: (int(e), round((e - start) * 30 / 3600, 2)) for s, e in example.items()})
