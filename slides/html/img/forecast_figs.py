"""Forecasting vocabulary on Bd Sébastopol: context, origin and horizon, then a fan chart.

Run from this folder: python forecast_figs.py. The fan chart uses the quantiles of the same hour over the
8 previous weeks, the simplest probabilistic forecast, so no model output is invented. The pinball loss
and the CRPS figures follow.
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = Path(__file__).parents[3] / "data/sebastopol.parquet"
PRIMARY, ACCENT, MUTED, RULE, PAPER, INK, TINT = "#1f6f50", "#a8680f", "#716b5e", "#c4b89a", "#f5f0e4", "#24221d", "#e8e0cb"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 15, "svg.fonttype": "none"})
HERE = Path(__file__).parent

seb = pd.read_parquet(DATA)
y = seb.groupby("date")["bike_count"].sum(min_count=1).asfreq("h").interpolate(limit=3)
y.index = y.index.tz_localize("UTC").tz_convert("Europe/Paris").tz_localize(None)
ORIGIN, H = pd.Timestamp("2025-06-03 00:00"), 72
context, future = y[ORIGIN - pd.Timedelta(days=7):ORIGIN - pd.Timedelta(hours=1)], y[ORIGIN:ORIGIN + pd.Timedelta(hours=H - 1)]


def axes(figsize=(8.5, 3.6)):
    fig, ax = plt.subplots(figsize=figsize, facecolor=PAPER)
    ax.set_facecolor(PAPER)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(RULE)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_ylabel("bikes per hour", color=MUTED)
    return fig, ax


def save(fig, name):
    out = HERE / name
    fig.savefig(out, facecolor=PAPER)
    out.write_text(re.sub(r"font-family: [^;\"]*", "font-family: sans-serif", out.read_text()))
    plt.close(fig)


# 1. Context, origin, horizon
fig, ax = axes()
top = 1.25 * max(context.max(), future.max())
ax.axvspan(future.index[0], future.index[-1], color=TINT, lw=0)
ax.plot(context.index, context, color=PRIMARY, lw=1.8)
ax.plot(future.index, future, color=MUTED, lw=1.2, ls=":", alpha=.8)
ax.axvline(ORIGIN, color=ACCENT, lw=1.5)
ax.text(ORIGIN - pd.Timedelta(hours=2), top * .97, "origin", color=ACCENT, ha="right", va="bottom", fontweight="bold")
ax.annotate("", (context.index[0], top * .88), (ORIGIN, top * .88), arrowprops=dict(arrowstyle="<->", color=PRIMARY))
ax.text(context.index[len(context) // 2], top * .9, "context: what the model reads", color=PRIMARY, ha="center", va="bottom")
ax.text(future.index[len(future) // 2], top * .9, "horizon", color=INK, ha="center", va="bottom")
ax.set_ylim(0, top * 1.08)
ax.set_yticks([1000, 2000, 3000])  # no 0: it would sit on the first day label
ax.set_xlim(context.index[0], future.index[-1])
ticks = pd.date_range(context.index[0].normalize(), future.index[-1], freq="D")
ax.set_xticks(ticks, [d.strftime("%a") for d in ticks])
fig.tight_layout()
save(fig, "forecast_setup.svg")

# 2. Fan chart: quantiles of the same hour over the 8 previous weeks
past = np.stack([y[ORIGIN - pd.Timedelta(weeks=w):ORIGIN - pd.Timedelta(weeks=w) + pd.Timedelta(hours=H - 1)].to_numpy()
                 for w in range(1, 9)])
q10, q50, q90 = np.nanquantile(past, [.1, .5, .9], axis=0)
shown = context[-72:]
fig, ax = axes()
ax.plot(shown.index, shown, color=PRIMARY, lw=1.8)
ax.fill_between(future.index, q10, q90, color=ACCENT, alpha=.25, lw=0, label="10% to 90%")
ax.plot(future.index, q50, color=ACCENT, lw=2, label="median")
ax.plot(future.index, future, color=INK, lw=1.2, ls=":", label="what happened")
ax.axvline(ORIGIN, color=ACCENT, lw=1.2, ls="--")
ax.legend(frameon=False, loc="upper left", labelcolor=MUTED, fontsize=13, ncol=3)
ax.set_ylim(0, 1.3 * max(np.nanmax(q90), future.max(), shown.max()))
ax.set_xlim(shown.index[0], future.index[-1])
ticks = pd.date_range(shown.index[0].normalize(), future.index[-1], freq="D")
ax.set_xticks(ticks, [d.strftime("%a %d") for d in ticks])
fig.tight_layout()
save(fig, "fan_chart.svg")
# 3. Pinball loss: under-forecasts cost q per unit, over-forecasts 1 - q
fig, ax = plt.subplots(figsize=(5.5, 3.8), facecolor=PAPER)
ax.set_facecolor(PAPER)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.spines["left"].set_position("zero")
ax.spines["bottom"].set_position("zero")
for side in ("left", "bottom"):
    ax.spines[side].set_color(RULE)
ax.tick_params(colors=MUTED, length=0)
err = np.linspace(-1, 1, 201)
for q, color in [(.1, PRIMARY), (.5, MUTED), (.9, ACCENT)]:
    ax.plot(err, np.maximum(q * err, (q - 1) * err), color=color, lw=2.5)
    ax.text(1.02, q, f"q = {q}", color=color, va="center", fontweight="bold")
ax.set_xticks([-1, 1], ["too high", "too low"])
ax.set_yticks([])
ax.set_xlabel(r"$y - \hat y_q$", color=MUTED, loc="right")
ax.set_ylabel(r"$\rho_q$", color=MUTED, rotation=0, loc="top")
ax.set_xlim(-1.05, 1.3)
ax.set_ylim(0, 1)
fig.tight_layout()
save(fig, "pinball.svg")

# 4. CRPS: the gap between the CDF of 9 quantiles at one hour and the step at what happened
HOUR = 8
levels = np.linspace(.1, .9, 9)
qs = np.nanquantile(past[:, HOUR], levels)
obs = future.iloc[HOUR]
lo, hi = min(qs[0], obs) - 300, max(qs[-1], obs) + 300
z = np.linspace(lo, hi, 600)
cdf = np.interp(z, qs, levels, left=0, right=1)
step = (z >= obs).astype(float)
fig, ax = axes(figsize=(6, 3.8))
ax.fill_between(z, cdf, step, color=ACCENT, alpha=.25, lw=0)
ax.plot(z, cdf, color=ACCENT, lw=2.5, label="forecast CDF $F$")
ax.plot(z, step, color=INK, lw=1.8, ls=":", label="what happened: 1{y ≤ z}")
ax.plot(qs, levels, "o", color=ACCENT, ms=5)
ax.set_ylabel("probability", color=MUTED)
ax.set_xlabel("bikes per hour", color=MUTED)
ax.set_yticks([0, .5, 1])
ax.set_ylim(-.02, 1.25)
ax.set_xlim(lo, hi)
ax.legend(frameon=False, loc="upper left", labelcolor=MUTED, fontsize=13)
fig.tight_layout()
save(fig, "crps.svg")
# 5. Normalization: two counters 60x apart, each standardized on its own context, then arcsinh on the spikes
plt.rcParams["svg.hashsalt"] = "norm"
COUNTERS = {"Totem 73 boulevard de Sébastopol S-N": ("Sébastopol", PRIMARY),
            "Face au 8 avenue de la porte de Charenton NO-SE": ("Porte de Charenton", ACCENT)}
raw = pd.read_parquet(DATA.parent / "bike-counters-2025.parquet", columns=["date", "counter_name", "bike_count"])
raw = raw[raw["counter_name"].isin(COUNTERS) & (raw["date"] >= ORIGIN - pd.Timedelta(days=5)) & (raw["date"] < ORIGIN + pd.Timedelta(days=2))]
fig = plt.figure(figsize=(7.6, 5.2), facecolor=PAPER)
grid = fig.add_gridspec(2, 2, width_ratios=[2.3, 1])
top, bottom, curve = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
for ax in (top, bottom, curve):
    ax.set_facecolor(PAPER)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(RULE)
    ax.tick_params(colors=MUTED, length=0)
for ax in (top, bottom):
    ax.axvspan(ORIGIN - pd.Timedelta(days=5), ORIGIN, color=TINT, lw=0)
    ax.axvline(ORIGIN, color=INK, lw=1.2, ls="--")
zz = np.linspace(-1.5, 5, 200)
curve.plot(zz, zz, color=RULE, lw=1.2, ls="--")
curve.plot(zz, np.arcsinh(zz), color=INK, lw=2)
for name, (label, color) in COUNTERS.items():
    s_ = raw[raw["counter_name"] == name].set_index("date")["bike_count"].sort_index()
    ctx = s_[s_.index < ORIGIN]
    z = (s_ - ctx.mean()) / ctx.std()
    top.plot(s_.index, s_, color=color, lw=1.6, label=f"{label}, {ctx.mean():.0f} bikes/h")
    bottom.plot(z.index, z, color=color, lw=1.4)
    curve.plot([z.max()], [np.arcsinh(z.max())], "o", color=color, ms=7)
    curve.plot([z.max(), z.max()], [np.arcsinh(z.max()), z.max()], color=color, lw=1.2, ls=":")
top.set_ylabel("bikes per hour", color=MUTED)
top.legend(frameon=False, loc="upper left", labelcolor=MUTED, fontsize=13, ncol=2, bbox_to_anchor=(0, 1.18))
top.text(ORIGIN - pd.Timedelta(days=2.5), top.get_ylim()[1] * .9, "context: μ, σ", color=MUTED, ha="center")
bottom.set_ylabel("(y − μ) / σ", color=MUTED)
ticks = pd.date_range((ORIGIN - pd.Timedelta(days=5)).normalize(), ORIGIN + pd.Timedelta(days=2), freq="D")
top.set_xticks(ticks, [])
bottom.set_xticks(ticks[::2], [d.strftime("%a") for d in ticks[::2]])
curve.set_xlabel("(y − μ) / σ", color=MUTED)
curve.set_title("arcsinh", color=INK, fontsize=15)
curve.set_xticks([0, 2, 4])
curve.set_yticks([0, 2, 4])
bottom.set_gid("norm")
curve.set_gid("asinh")
fig.tight_layout()
save(fig, "normalize.svg")
print("crps hour", future.index[HOUR], "quantiles", qs.round(), "observed", obs)
print("context", context.index[0], "->", ORIGIN, "| horizon", H, "h")

# 6. The three scores of the notebook, on the fan chart forecast: MASE, WQL (pinball loss), coverage
plt.rcParams["svg.hashsalt"] = "metrics"
hours = future.index
naive = y[ORIGIN - pd.Timedelta(weeks=1):ORIGIN - pd.Timedelta(weeks=1) + pd.Timedelta(hours=H - 1)].to_numpy()
four_weeks = y[ORIGIN - pd.Timedelta(weeks=5):ORIGIN - pd.Timedelta(hours=1)].to_numpy()
scale = np.nanmean(np.abs(four_weeks[168:] - four_weeks[:-168]))
err_model = np.nanmean(np.abs(future.to_numpy() - q50))


def small(title):
    fig, ax = axes(figsize=(4.4, 2.9))
    ax.set_title(title, color=INK, fontsize=15, loc="left")
    ax.set_xlim(hours[0], hours[-1])
    ticks = pd.date_range(hours[0], hours[-1], freq="D")
    ax.set_xticks(ticks, [d.strftime("%a") for d in ticks])
    ax.set_yticks([])
    ax.set_ylabel("")
    return fig, ax


fig, ax = small(f"MASE = {err_model:.0f} / {scale:.0f} = {err_model / scale:.2f}")
ax.fill_between(hours, future, q50, color=ACCENT, alpha=.3, lw=0, label="error")
ax.plot(hours, q50, color=ACCENT, lw=1.8)
ax.plot(hours, future, color=INK, lw=1.2, ls=":", label="truth")
ax.plot(hours, naive, color=MUTED, lw=1.2, ls="--", label="last week")
ax.legend(frameon=False, loc="upper left", labelcolor=MUTED, fontsize=11, ncol=3)
ax.set_ylim(0, 1.35 * np.nanmax([future.max(), q50.max(), np.nanmax(naive)]))
fig.tight_layout()
save(fig, "metric_mase.svg")

fig, ax = small(r"WQL: pinball loss $\rho_q$ per quantile")
for q, line, color in [(.1, q10, PRIMARY), (.5, q50, MUTED), (.9, q90, ACCENT)]:
    ax.plot(hours, line, color=color, lw=1.6, label=f"q = {q}")
ax.plot(hours, future, color=INK, lw=1.2, ls=":")
for i in range(6, H, 12):
    for line, color in [(q10, PRIMARY), (q90, ACCENT)]:
        ax.plot([hours[i]] * 2, [future.iloc[i], line[i]], color=color, lw=2.2, alpha=.8)
ax.legend(frameon=False, loc="upper left", labelcolor=MUTED, fontsize=11, ncol=3)
ax.set_ylim(0, 1.35 * max(future.max(), np.nanmax(q90)))
fig.tight_layout()
save(fig, "metric_wql.svg")

inside = (future.to_numpy() >= q10) & (future.to_numpy() <= q90)
fig, ax = small(f"coverage = {inside.mean():.0%} of the hours")
ax.fill_between(hours, q10, q90, color=ACCENT, alpha=.22, lw=0)
ax.plot(hours[inside], future[inside], "o", color=PRIMARY, ms=3.5, label="inside")
ax.plot(hours[~inside], future[~inside], "o", color="#b5525a", ms=3.5, label="outside")
ax.legend(frameon=False, loc="upper left", labelcolor=MUTED, fontsize=11, ncol=2)
ax.set_ylim(0, 1.35 * max(future.max(), np.nanmax(q90)))
fig.tight_layout()
save(fig, "metric_coverage.svg")
