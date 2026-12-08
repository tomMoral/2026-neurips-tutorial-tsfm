"""Missing and zero days of every Paris bike counter, 2024-2025. Run from this folder: python missing_2025.py."""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = Path(__file__).parents[3] / "data/bike-counters-2025.parquet"
PRIMARY, ACCENT, MUTED, INK, PAPER = "#1f6f50", "#a8680f", "#716b5e", "#24221d", "#f5f0e4"
COUNTED = "#c9d9cc"  # primary at 25% over the paper
plt.rcParams.update({"font.family": "sans-serif", "font.size": 15, "svg.fonttype": "none"})
OUT = Path(__file__).parent / "missing_2025.svg"

sites = pd.read_parquet(DATA)
daily = (sites.set_index("date").groupby("counter_name", observed=True)["bike_count"]
         .resample("D").agg(lambda c: np.nan if c.isna().all() else c.sum()).unstack())
state = np.where(daily.isna(), 2, np.where(daily == 0, 1, 0))
order = np.lexsort((state == 1).sum(axis=1)[None].tolist() + [(state == 2).sum(axis=1)])
state = state[order]
n_sites, n_days = state.shape


def longest_run(row):
    runs = np.diff(np.flatnonzero(np.diff(np.r_[0, row, 0])).reshape(-1, 2), axis=1)
    return runs.max() if runs.size else 0


long_gaps = sum(longest_run(r == 2) > 7 for r in state)
with_zeros = int(((state == 1).sum(axis=1) > 0).sum())
complete = int((state == 0).all(axis=1).sum())

fig, ax = plt.subplots(figsize=(11, 3.4), facecolor=PAPER)
cmap = plt.matplotlib.colors.ListedColormap([COUNTED, ACCENT, INK])
ax.imshow(state, aspect="auto", cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
starts = daily.columns[(daily.columns.day == 1) & daily.columns.month.isin([1, 4, 7, 10])]
ax.set_xticks([daily.columns.get_loc(m) for m in starts], starts.strftime("%b %Y"))
ax.set_yticks([])
ax.set_title(f"{n_sites} counters, one row each, one column per day", loc="left", color=MUTED, fontsize=14)
for side in ax.spines.values():
    side.set_visible(False)
ax.tick_params(colors=MUTED, length=0)
notes = [(f"{complete} counters", "complete", PRIMARY), (f"{long_gaps} counters", "offline more than a week", INK),
         (f"{with_zeros} counters", "with days of zeros", ACCENT)]
for k, (big, small, color) in enumerate(notes):
    y = .88 - .36 * k
    ax.text(1.03, y, big, transform=ax.transAxes, color=color, fontsize=19, fontweight="bold", va="center")
    ax.text(1.03, y - .13, small, transform=ax.transAxes, color=MUTED, fontsize=14, va="center")
fig.subplots_adjust(left=.04, right=.76, top=.88, bottom=.12)
fig.savefig(OUT, facecolor=PAPER, dpi=200)
OUT.write_text(re.sub(r"font-family: [^;\"]*", "font-family: sans-serif", OUT.read_text()))
print(n_sites, "sites", complete, "complete", long_gaps, "long gaps", with_zeros, "with zeros")
