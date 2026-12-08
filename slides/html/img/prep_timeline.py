"""The opening joke: forecasting the progress of these slides, one forecast update per covariate.

Run from this folder: python prep_timeline.py. Writes prep/1.svg to prep/8.svg, one per click,
and prep/timeline.gif with the same steps.
The event dates below are the story: edit them in one place.
"""
import io
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

PRIMARY, ACCENT, MUTED, RULE, PAPER, INK, TINT = "#1f6f50", "#a8680f", "#716b5e", "#c4b89a", "#f5f0e4", "#24221d", "#e8e0cb"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 16, "svg.fonttype": "none"})
OUT = Path(__file__).parent / "prep"

START, END = pd.Timestamp("2026-06-01"), pd.Timestamp("2026-12-08")
TODAY = pd.Timestamp("2026-12-03")
days = pd.date_range(START, END, freq="h")
t = np.asarray((days - START) / pd.Timedelta(days=1), dtype=float)
T = t[-1]


def at(date):
    return float((pd.Timestamp(date) - START) / pd.Timedelta(days=1))


def when(x):
    return START + pd.Timedelta(days=x)


def ramp(t0, t1, v0, v1, x, flat=()):
    """Smooth progress from v0 at t0 to v1 at t1, frozen over the (a, b) periods in flat."""
    speed = np.ones_like(x)
    for a, b in flat:
        speed[(x >= a) & (x < b)] = 0
    s = np.cumsum(speed * ((x >= t0) & (x <= t1)))
    s = s / max(s.max(), 1)
    s = s * s * (3 - 2 * s)
    return v0 + (v1 - v0) * s


# The actual progress of the slides, known up to "now" at each step
soon, email, meeting = at("2026-10-12"), at("2026-11-18"), at("2026-11-21")
actual = 2 + ramp(soon, email, 0, 78, t)
actual[t >= email] = 25
actual[t >= meeting] = (75 + ramp(meeting, at(TODAY), 0, 20, t))[t >= meeting]
august = (at("2026-08-01"), at("2026-09-01"))
son = at("2026-07-01")
rng = np.random.default_rng(0)
wiggle = np.interp(t, np.arange(int(T) + 1), np.cumsum(rng.normal(size=int(T) + 1)) * .9)

# Each step: now, the forecast median from now on, its spread, the caption, the covariates shown
steps = [
    (START, ramp(0, T - 14, 0, 100, t), 4, "The plan: done two weeks before the tutorial", []),
    (START, ramp(0, T - 14, 0, 100, t, flat=[august]), 6, "Prior information: we are French, we do not work in August", ["august"]),
    (pd.Timestamp("2026-07-01"), None, 8, "Observed: the usual academic pattern, nothing happens", ["august"]),
    (pd.Timestamp("2026-07-01"), "son", 14, "Covariate, 1 July: a son. Less smooth, still on time", ["august", "son"]),
    (pd.Timestamp("2026-09-30"), "grim", 26, "September: still nothing, and no sleep", ["august", "son", "sleep"]),
    (pd.Timestamp("2026-10-12"), "soon", 10, "Forgotten covariate: realizing it is coming soon", ["august", "son", "sleep", "soon"]),
    (pd.Timestamp("2026-11-19"), "seats", 24, 'Email from the organizers: "the room has 3700 seats"', ["august", "son", "sleep", "soon", "email"]),
    (TODAY, "today", 3, "A meeting with Ievgen and Théo: the real drop was 5%. 95% today", ["august", "son", "sleep", "soon", "email", "meeting"]),
]
EVENTS = {"son": (son, "son", 104), "soon": (soon, "coming soon", 104), "email": (email, '"3700 seats"', 112), "meeting": (meeting, "Ievgen & Théo", 112)}

frames = []
for k, (now, kind, spread, caption, shown) in enumerate(steps, start=1):
    n = at(now)
    past = t <= n
    level = actual[past][-1]
    future = t >= n
    if isinstance(kind, np.ndarray):
        median = kind
    elif kind is None:
        median = ramp(n, T, level, 100, t, flat=[august])
    elif kind == "son":
        # Nothing until the end of August, then a bumpy ramp that still lands on time
        restart = august[1]
        u = (t - restart).clip(0) / (T - restart)
        bridge = np.where(t >= restart, wiggle - wiggle[t >= restart][0], 0)
        median = ramp(restart, T, level, 100, t) + 3 * (bridge - u * bridge[-1])
    elif kind == "grim":
        median = ramp(n, T, level, 38, t)
    elif kind == "soon":
        median = ramp(n, T, level, 100, t)
    elif kind == "seats":
        median = ramp(n, T, level, 62, t)
    else:
        median = ramp(n, T, level, 100, t)
    median = np.clip(median, 0, 100)
    width = spread * np.sqrt((t - n).clip(0) / max(T - n, 1))

    fig, ax = plt.subplots(figsize=(10, 4.6), facecolor=PAPER)
    ax.set_facecolor(PAPER)
    if "august" in shown:
        ax.axvspan(when(august[0]), when(august[1]), color=TINT, lw=0)
        ax.text(when(august[0] + 15), 104, "August", ha="center", color=MUTED, fontsize=14)
    if "sleep" in shown:
        ax.axvspan(when(son), when(at("2026-09-30")), ymax=.04, color=ACCENT, alpha=.35, lw=0)
        ax.text(when(son + 4), 7, "no sleep", color=ACCENT, fontsize=14)
    for key in shown:
        if key in EVENTS:
            x, label, y = EVENTS[key]
            ax.axvline(when(x), color=ACCENT, lw=1.2, ls=":")
            ax.text(when(x + 1.5 if key == "meeting" else x - 1.5), y, label, ha="left" if key == "meeting" else "right", color=ACCENT, fontsize=14, fontweight="bold")
    ax.fill_between(days[future], (median - width)[future].clip(0, 100), (median + width)[future].clip(0, 100),
                    color=ACCENT, alpha=.25, lw=0)
    ax.plot(days[future], median[future], color=ACCENT, lw=2, ls="--", label="forecast")
    ax.plot(days[past], actual[past], color=PRIMARY, lw=3, label="slides done")
    ax.plot(days[past][-1], level, "o", color=PRIMARY, ms=7)
    if k == len(steps):
        ax.text(days[past][-1] + pd.Timedelta(days=3), level - 4, "95%", ha="left", color=PRIMARY, fontsize=18, fontweight="bold")
    ax.axvline(END, color=INK, lw=1.5)

    ax.set_ylim(0, 118)
    ax.set_xlim(START, END + pd.Timedelta(days=16))
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    months = pd.date_range(START, "2026-11-01", freq="MS")
    ax.set_xticks(list(months) + [END], [d.strftime("%b") for d in months] + ["tutorial"])
    ax.set_title(caption, loc="left", color=INK, fontsize=19, pad=12)
    ax.legend(loc="upper left", bbox_to_anchor=(.19, .86), frameon=False, labelcolor=MUTED, fontsize=14)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(RULE)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=RULE, lw=.6, alpha=.6)
    # Fixed margins: tight_layout would shrink the axes on the frames whose labels reach further
    fig.subplots_adjust(left=.09, right=.97, top=.87, bottom=.1)
    out = OUT / f"{k}.svg"
    fig.savefig(out, facecolor=PAPER)
    # The GIF stands alone, so its frames carry the slide title
    fig.suptitle("Forecasting these slides, with covariates", x=.02, ha="left", color=PRIMARY, fontsize=22)
    fig.subplots_adjust(top=.8)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110, facecolor=PAPER)
    frames.append(Image.open(buffer).convert("RGB"))
    plt.close(fig)
    out.write_text(re.sub(r"font-family: [^;\"]*", "font-family: sans-serif", out.read_text()))

frames[0].save(OUT / "timeline.gif", save_all=True, append_images=frames[1:], duration=2000, loop=0)
