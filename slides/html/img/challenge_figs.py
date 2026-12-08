"""Figures of the open challenges of Part 1: the error rises on public-holiday weeks, which the average hides; a sketch of
scenarios and what-ifs.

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

# A sketch of the third challenge: what the models give (a band per hour) against what a decision needs
# (scenarios, and how they move when a known-future covariate is changed)
OUT2 = Path(__file__).parent / "challenge_scenarios.svg"
t = np.linspace(0, 3, 300)
day = lambda t: np.exp(-((t % 1 - .35) / .06) ** 2) + .8 * np.exp(-((t % 1 - .75) / .07) ** 2)
rng = np.random.default_rng(1)
fig, (band, paths) = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True, facecolor=PAPER)
band.fill_between(t, .75 * day(t), 1.25 * day(t) + .05, color=ACCENT, alpha=.3, lw=0)
band.plot(t, day(t), color=ACCENT, lw=2)
band.set_title("models give a band per hour", color=INK, fontsize=13, loc="left", pad=24)
# Each scenario is a whole path; the what-if moves every path, so the full distribution of day 2 shifts and narrows
rain = np.select([t < 1, t < 2], [1, .55], .8)  # a rainy day 2, and a day 3 that does not fully recover
paths.axvspan(1, 2, color=MUTED, alpha=.15, lw=0)
for k in range(5):
    scale, drift = 1 + .12 * rng.standard_normal(), .03 * rng.standard_normal(t.size).cumsum() / 8
    paths.plot(t, day(t) * scale + drift, color=PRIMARY, lw=1.2, alpha=.7)
    after = t >= .95  # the what-if only differs from the rain on
    wider = 1 + .25 * rng.standard_normal() * (t > 2)  # and more uncertain after the change
    paths.plot(t[after], (day(t) * scale * rain * wider + drift)[after], color=ACCENT, lw=1.3, ls="--")
paths.plot([], [], color=PRIMARY, lw=1.5, label="scenarios")
paths.plot([], [], color=ACCENT, lw=1.5, ls="--", label="the same, if it rains on day 2")
paths.legend(frameon=False, loc="lower left", fontsize=11, ncol=2, bbox_to_anchor=(0, .98), handlelength=1.5)
paths.set_title("decisions need scenarios", color=INK, fontsize=13, loc="left", pad=24)
for ax in (band, paths):
    ax.set_facecolor(PAPER)
    ax.set_xticks([.5, 1.5, 2.5], ["day 1", "day 2", "day 3"])
    ax.set_yticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.tick_params(colors=MUTED, length=0)
fig.tight_layout()
fig.savefig(OUT2, facecolor=PAPER)
OUT2.write_text(re.sub(r"font-family: [^;\"]*", "font-family: sans-serif", OUT2.read_text()))
