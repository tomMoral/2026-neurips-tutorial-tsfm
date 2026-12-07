"""Figures of part 1 of the EEG section (challenges in EEG), as PDFs in the colours of the tm theme.

Run from the repo root, so that tsfm_utils imports:
    python slides/fig/eeg1_challenges/make_figures.py
The EEG data are downloaded to ~/mne_data by MNE and pooch on the first run. The
per-epoch stages and ages of the 76 Sleep-EDF nights are read from the cache of the
probing experiments (.cache/eeg_probing/sleep_meta.npz, made by
slides/fig/eeg_probing/sleep.py), and the Siena recordings list from
slides/fig/eeg_probing/siena_recordings.csv.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import mne
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import tsfm_utils as tu  # noqa: E402

INK, MUTED, PRIMARY, ACCENT, RULE = "#24221d", "#716b5e", "#1f6f50", "#a8680f", "#c4b89a"
OUT = Path(__file__).parent
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 11.5, "text.color": INK,
    "axes.edgecolor": RULE, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.transparent": True, "savefig.bbox": "tight",
})
mne.set_log_level("WARNING")


def bare(ax):
    """No axes at all: a signal snippet."""
    ax.set_axis_off()


def scale_bar(ax, x, y, size, label):
    ax.plot([x, x], [y, y + size], color=INK, lw=1, clip_on=False)
    ax.text(x, y + size / 2, " " + label, fontsize=8, color=MUTED, va="center")


# ============================================================================
# Snippets of the four tasks, for the grid of the first frame
# ============================================================================
X, y, subject = tu.load_sleep_data(subjects=[0])
freqs, psd = welch(X[:, 0], fs=100, nperseg=400, axis=-1)
spindle = psd[:, (freqs >= 12) & (freqs < 15)].sum(-1) / psd[:, (freqs >= .5) & (freqs < 30)].sum(-1)
clean = np.abs(X).max((1, 2)) < 150

# --- Sleep staging: one N2 epoch with spindles, then the next stages as labels
n2 = np.flatnonzero((y == tu.SLEEP_STAGES.index("N2")) & clean)
i = n2[np.argsort(spindle[n2])[int(.9 * len(n2))]]
fig, ax = plt.subplots(figsize=(2.6, 1.4))
t = np.arange(3000) / 100
ax.plot(t, X[i, 0], color=PRIMARY, lw=.4)
ax.plot(t, X[i, 1] - 90, color=ACCENT, lw=.4)
ax.set_xlim(0, 30)
bare(ax)
scale_bar(ax, 30.3, -100, 100, "100 µV")
fig.savefig(OUT / "snippet_sleep.pdf")
plt.close(fig)

# --- Age: a whole night, as a spectrogram strip (Sleep-EDF, subject 0)
level = np.array([4, 2, 1, 0, 3])[y]
hours = np.arange(len(y)) * tu.SLEEP_EPOCH_SECONDS / 3600
power = 10 * np.log10(psd[:, freqs <= 20])
fig, axes = plt.subplots(2, 1, figsize=(2.6, 1.4), sharex=True, height_ratios=[1, 1.6])
axes[0].step(hours, level, where="post", color=PRIMARY, lw=.6)
vmin, vmax = np.percentile(power, [5, 99])
axes[1].imshow(power.T, origin="lower", aspect="auto", cmap="magma", vmin=vmin, vmax=vmax,
               extent=[0, hours[-1], 0, 20], interpolation="none")
for ax in axes:
    bare(ax)
fig.subplots_adjust(hspace=.08)
fig.savefig(OUT / "snippet_age.pdf")
plt.close(fig)

# --- Seizure: 2.5 min of Siena PN00-1, 3 right temporal electrodes, the seizure in ochre
Xs, ys, _, start, ch_s = tu.load_siena(recordings=["PN00-1"], window_seconds=10)
long = Xs.transpose(1, 0, 2).reshape(len(ch_s), -1)  # back to (channels, times) at 200 Hz
onset, end = tu.SIENA_SEIZURES["PN00-1"]
t0, t1 = onset - 40, end + 40
seg = long[[ch_s.index(c) for c in ["F8", "T4", "T6"]], t0 * tu.SIENA_SFREQ:t1 * tu.SIENA_SFREQ]
seg = mne.filter.filter_data(seg.astype(float), tu.SIENA_SFREQ, 1, 30)
tt = np.arange(seg.shape[1]) / tu.SIENA_SFREQ / 60
gap = 220
fig, ax = plt.subplots(figsize=(2.6, 1.4))
for k in range(len(seg)):
    inside = (tt * 60 + t0 >= onset) & (tt * 60 + t0 < end)
    trace = np.clip(seg[k], -1.3 * gap, 1.3 * gap) - gap * k
    ax.plot(tt, np.where(inside, np.nan, trace), color=PRIMARY, lw=.2)
    ax.plot(tt, np.where(inside, trace, np.nan), color=ACCENT, lw=.2)
ax.set_xlim(0, tt[-1])
ax.set_ylim(-gap * 2.6, gap * .6)
bare(ax)
fig.savefig(OUT / "snippet_seizure.pdf", dpi=300)
plt.close(fig)

# --- Motor imagery: C3, Cz and C4 of one trial, the cue at 2 s
Xm, ym, sm, ch = tu.load_motor_imagery(subjects=[3], tmin=0, tmax=7)
right = np.flatnonzero(ym == 1)
trial = right[np.abs(Xm[right] - np.median(Xm[right], -1, keepdims=True)).max((1, 2)).argmin()]
shown = mne.filter.filter_data(Xm[trial].astype(float), tu.MI_SFREQ, 1, 40)
tm = np.arange(shown.shape[-1]) / tu.MI_SFREQ
fig, ax = plt.subplots(figsize=(2.6, 1.4))
gap = 4 * np.median(shown.std(-1))
for k, c in enumerate(["C3", "Cz", "C4"]):
    ax.plot(tm, shown[ch.index(c)] - gap * k, color=PRIMARY, lw=.4)
ax.axvspan(2, 6, color=RULE, alpha=.3, lw=0)
ax.set_xlim(0, 7)
bare(ax)
fig.savefig(OUT / "snippet_mi.pdf")
plt.close(fig)

# ============================================================================
# Sleep staging: one epoch per stage (subject 0), and the share of each stage (76 nights)
# ============================================================================
def ratio(lo, hi):
    return psd[:, (freqs >= lo) & (freqs < hi)].sum(-1) / psd[:, (freqs >= .5) & (freqs < 30)].sum(-1)


marker = {"W": ratio(8, 12), "N1": ratio(4, 8), "N2": ratio(12, 15), "N3": ratio(.5, 2), "REM": ratio(4, 8)}
labels = {"W": "alpha (8-12 Hz)", "N1": "slower theta", "N2": "spindles (12-15 Hz)",
          "N3": "large slow waves", "REM": "theta + eye movements"}
meta = np.load(ROOT / ".cache/eeg_probing/sleep_meta.npz")
share = np.bincount(meta["y"], minlength=5) / len(meta["y"])
print("share of each stage:", dict(zip(tu.SLEEP_STAGES, share.round(3))))

fig = plt.figure(figsize=(6.4, 3.0))
grid = fig.add_gridspec(1, 2, width_ratios=[3.2, 1], wspace=.18)
ax = fig.add_subplot(grid[0])
gap = 110
for k, stage in enumerate(tu.SLEEP_STAGES):
    candidates = np.flatnonzero((y == k) & clean)
    m = marker[stage][candidates]
    i = candidates[np.argsort(m)[int(.9 * len(m))]]  # 90th percentile: clear but not extreme
    for c, color in enumerate([PRIMARY, ACCENT]):
        ax.plot(t, X[i, c] - gap * (2 * k + .5 * c), color=color, lw=.35)
    ax.text(-.4, -gap * 2 * k - gap * .25, stage, ha="right", va="center", fontsize=11.5, color=INK, weight="bold")
    ax.text(30, -gap * 2 * k + gap * .5, labels[stage], ha="right", va="bottom", fontsize=9, color=MUTED,
            bbox=dict(fc="#f5f0e4", ec="none", alpha=.85, pad=.4))
ax.set_xlim(0, 30); ax.set_ylim(-gap * 9.3, gap * 1.1)
ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xlabel("time (s)")
ax.text(0, gap * 1.0, "Fpz-Cz", color=PRIMARY, fontsize=9, va="bottom")
ax.text(6.5, gap * 1.0, "Pz-Oz", color=ACCENT, fontsize=9, va="bottom")
scale_bar(ax, 30.4, -gap * 9, 100, "100 µV")
ax = fig.add_subplot(grid[1], sharey=ax)
rows = -gap * (2 * np.arange(5) + .25)  # level with the traces of each stage
ax.barh(rows, share * 100, height=gap * 1.1, color=[PRIMARY if s > .2 else ACCENT for s in share])
for row, s in zip(rows, share):
    ax.text(s * 100 + 1, row, f"{s:.0%}", va="center", fontsize=10.5, color=INK)
ax.tick_params(axis="y", left=False, labelleft=False)
ax.set_xticks([])
ax.spines["bottom"].set_visible(False)
ax.set_xlim(0, 48)
ax.set_title("share of epochs, 76 nights", fontsize=10.5, color=MUTED)
fig.savefig(OUT / "sleep_staging.pdf")
plt.close(fig)

# ============================================================================
# Motor imagery: change of mu power from rest, imagining each hand (9 subjects)
# ============================================================================
# mu power (8-13 Hz) from 2.5 to 5.5 s (imagery, cue at 2 s) against 0.5 to 1.5 s (rest,
# fixation cross), in % per subject and hand, then averaged over the 9 subjects
X_all, y_all, s_all, _ = tu.load_motor_imagery(tmin=0, tmax=7)
mu = mne.filter.filter_data(X_all.astype(float), tu.MI_SFREQ, 8, 13) ** 2
rest = mu[..., int(.5 * tu.MI_SFREQ):int(1.5 * tu.MI_SFREQ)].mean(-1)
imagery = mu[..., int(2.5 * tu.MI_SFREQ):int(5.5 * tu.MI_SFREQ)].mean(-1)
change = np.array([[(imagery[(s_all == subj) & (y_all == c)].mean(0)
                     / rest[(s_all == subj) & (y_all == c)].mean(0) - 1) * 100
                    for c in (0, 1)] for subj in np.unique(s_all)]).mean(0)
for c, hand in enumerate(["left", "right"]):
    print(f"MI, {hand} hand: C3 {change[c, ch.index('C3')]:.0f}%, C4 {change[c, ch.index('C4')]:.0f}%")

info = mne.create_info(ch, tu.MI_SFREQ, "eeg")
info.set_montage("standard_1005")
cmap = LinearSegmentedColormap.from_list("mu", [PRIMARY, "#f6f1e4", ACCENT])
vmax = 10
fig = plt.figure(figsize=(6.4, 2.9))
grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, .06], wspace=.15)
for c, hand in enumerate(["left", "right"]):
    ax = fig.add_subplot(grid[c])
    names = [n if n in ("C3", "C4") else "" for n in ch]
    im, _ = mne.viz.plot_topomap(change[c], info, axes=ax, cmap=cmap, vlim=(-vmax, vmax), show=False,
                                 contours=0, sensors=True, names=names, extrapolate="local")
    ax.set_title(f"imagine the {hand} hand", fontsize=12, color=INK)
cax = fig.add_subplot(grid[2])
bar = fig.colorbar(im, cax=cax, ticks=[-vmax, 0, vmax])
bar.ax.set_yticklabels([f"\u2212{vmax}%", "0", f"+{vmax}%"])
bar.outline.set_visible(False)
bar.set_label("mu power vs. rest", color=MUTED)
fig.savefig(OUT / "motor_imagery.pdf")
plt.close(fig)

# ============================================================================
# Seizures: 2.5 min around the onset of PN00-1, 6 temporal electrodes (Siena)
# ============================================================================
filtered = mne.filter.filter_data(long.astype(float), tu.SIENA_SFREQ, 1, 30)
recordings = pd.read_csv(ROOT / "slides/fig/eeg_probing/siena_recordings.csv")
recordings = recordings[recordings.kept]
seizure_seconds = sum(b - a for s in recordings.seizure_s for a, b in eval(s))
total_hours = recordings.minutes.sum() / 60
print(f"Siena: {len(recordings)} recordings, {recordings.patient.nunique()} patients, {total_hours:.1f} h, "
      f"{recordings.n_seizures.sum()} seizures, {seizure_seconds / 60:.1f} min of seizure "
      f"({seizure_seconds / 3600 / total_hours:.2%})")

z0, z1 = onset - 40, end + 40
fig, ax = plt.subplots(figsize=(6.4, 2.6))
shown_s = ["F7", "T3", "T5", "F8", "T4", "T6"]
zoom = filtered[[ch_s.index(c) for c in shown_s], z0 * tu.SIENA_SFREQ:z1 * tu.SIENA_SFREQ]
tz = np.arange(zoom.shape[1]) / tu.SIENA_SFREQ + z0 - onset
gap = 170
for k, c in enumerate(shown_s):
    ax.plot(tz, np.clip(zoom[k], -1.4 * gap, 1.4 * gap) - gap * k, color=INK, lw=.25)
    ax.text(tz[0] - 1.5, -gap * k, c, ha="right", va="center", fontsize=8.5, color=MUTED)
ax.text(tz[0] - 12, -gap, "left", ha="right", va="center", fontsize=9, color=MUTED, rotation=90)
ax.text(tz[0] - 12, -gap * 4, "right", ha="right", va="center", fontsize=9, color=MUTED, rotation=90)
ax.axvspan(0, end - onset, color=ACCENT, alpha=.18, lw=0)
ax.set_xlim(tz[0], tz[-1])
ax.set_ylim(-gap * 5.7, gap * 1.3)
ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xlabel("time from seizure onset (s)")
ax.text(35, gap * 1.1, "seizure, 70 s", ha="center", fontsize=10.5, color=ACCENT)
scale_bar(ax, tz[-1] + 1, -gap * 5.5, 100, "100 \u00b5V")
fig.savefig(OUT / "seizure.pdf", dpi=300)
plt.close(fig)

# ============================================================================
# Age: one label per night; the night itself changes with age (76 nights)
# ============================================================================
night = pd.DataFrame({"subject": meta["subject"], "age": meta["age"], "y": meta["y"]})
per_subject = night.groupby("subject").agg(age=("age", "first"),
                                           n3=("y", lambda s: (s == 3).mean() * 100),
                                           epochs=("y", "size"))
r = np.corrcoef(per_subject.age, per_subject.n3)[0, 1]
print(f"age: {len(per_subject)} subjects, {per_subject.age.min():.0f}-{per_subject.age.max():.0f} y, "
      f"{per_subject.epochs.median():.0f} epochs per night (median); corr(age, % N3) = {r:.2f}")
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.2), width_ratios=[1, 1.3])
axes[0].hist(per_subject.age, bins=np.arange(20, 105, 5), color=PRIMARY, rwidth=.85)
axes[0].set(xlabel="age (years)", ylabel="subjects")
axes[0].set_title(f"{len(per_subject)} subjects, one night each", fontsize=10.5, color=MUTED, loc="left")
axes[1].scatter(per_subject.age, per_subject.n3, s=12, color=ACCENT, lw=0)
axes[1].set(xlabel="age (years)", ylabel="% of the night in N3")
axes[1].set_title("deep sleep fades with age", fontsize=10.5, color=MUTED, loc="left")
fig.tight_layout(w_pad=2)
fig.savefig(OUT / "age.pdf")
plt.close(fig)

# ============================================================================
# Raw EEG with muscle and eye artefacts (BCI IV 2a, subject 1, eye movement run)
# ============================================================================
# The first 3 runs of each session record the EOG for calibration, without trials:
# the third one has the subject move the eyes.
path = Path.home() / "mne_data" / "MNE-bnci-data" / "~bci" / "database" / "001-2014" / "A01T.mat"
run = loadmat(path, struct_as_record=False, squeeze_me=True)["data"][2]
names = tu.MI_CHANNELS + tu.EOG_CHANNELS
shown = ["Fz", "FC3", "FCz", "C3", "Cz", "C4", "CP1", "Pz", "POz", "EOG1", "EOG2", "EOG3"]
t0, duration = 34.5, 6.0
segment = run.X[int(t0 * tu.MI_SFREQ):int((t0 + duration) * tu.MI_SFREQ), [names.index(c) for c in shown]]
segment = segment - np.median(segment, axis=0)
times = np.arange(len(segment)) / tu.MI_SFREQ
gap = 90
fig, ax = plt.subplots(figsize=(4.8, 2.7))
for i, channel in enumerate(shown):
    color = ACCENT if channel.startswith("EOG") else PRIMARY
    ax.plot(times, segment[:, i] - gap * i, color=color, lw=.5)
ax.axvspan(0, 3.7, color=RULE, alpha=.25, lw=0)
ax.text(1.85, gap * 1.3, "fast burst: muscle", ha="center", fontsize=9, color=MUTED)
ax.text(4.85, gap * 1.3, "eye movements", ha="center", fontsize=9, color=ACCENT)
ax.set_ylim(-gap * (len(shown) + 4.5), gap * 1.7)
ax.set_yticks(-gap * np.arange(len(shown)), shown, fontsize=8)
ax.set_xlabel("time (s)")
ax.set_xlim(0, duration)
scale_bar(ax, duration + .05, -gap * len(shown) + gap / 2, 100, "100 µV")
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.savefig(OUT / "raw_artifacts.pdf")
plt.close(fig)

# ============================================================================
# Montages: three motor imagery datasets on the same head, the electrodes they share in ochre
# ============================================================================
from mne.channels.layout import _find_topomap_coords  # noqa: E402

montage = mne.channels.make_standard_montage("standard_1005")
physionet_file = next((Path.home() / "mne_data" / "MNE-eegbci-data").rglob("*.edf"))
raw = mne.io.read_raw_edf(physionet_file, preload=False)
mne.datasets.eegbci.standardize(raw)
physionet = raw.ch_names
raw = mne.io.read_raw_edf(Path.home() / "mne_data" / "MNE-schirrmeister2017-data" / "test" / "8.edf", preload=False)
high_gamma = [c[4:] for c in raw.ch_names if c.startswith("EEG ")]
sets = [("BCI IV 2a", tu.MI_CHANNELS, 250), ("PhysioNet MI", physionet, 160), ("High-Gamma", high_gamma, 500)]
shared = set.intersection(*(set(c) for _, c, _ in sets))
print("montages:", {t: len(c) for t, c, _ in sets}, "shared:", len(shared))
positions = {}
for title, chans, _ in sets:
    placed = [c for c in chans if c in montage.ch_names]  # the mastoids M1, M2 have no position
    info = mne.create_info(placed, 100, "eeg")
    info.set_montage(montage)
    positions[title] = placed, _find_topomap_coords(info, picks=range(len(placed)))
radius = 1.06 * max(np.linalg.norm(xy, axis=1).max() for _, xy in positions.values())  # one head for all
fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.6))
for ax, (title, chans, sfreq) in zip(axes, sets):
    placed, xy = positions[title]
    ax.add_patch(plt.Circle((0, 0), radius, fill=False, color=RULE, lw=1))
    ax.plot([-.12 * radius, 0, .12 * radius], [radius * .99, radius * 1.13, radius * .99], color=RULE, lw=1)
    for side in (-1, 1):
        ax.add_patch(plt.matplotlib.patches.Ellipse((side * radius * 1.04, 0), .12 * radius, .3 * radius,
                                                    fill=False, color=RULE, lw=1))
    common = np.array([c in shared for c in placed])
    ax.scatter(*xy[~common].T, s=9, color=PRIMARY, zorder=3, lw=0)
    ax.scatter(*xy[common].T, s=14, color=ACCENT, zorder=4, lw=0)
    ax.set_xlim(-1.25 * radius, 1.25 * radius); ax.set_ylim(-1.25 * radius, 1.3 * radius)
    ax.set_aspect("equal")
    bare(ax)
    ax.set_title(title, fontsize=13, color=PRIMARY, weight="bold")
    ax.text(0, -1.35 * radius, f"{len(chans)} electrodes\n{sfreq} Hz", ha="center", va="top", fontsize=10.5, color=MUTED)
fig.savefig(OUT / "montages.pdf")
plt.close(fig)

# ============================================================================
# Each subject its own spectrum: N2 on Fpz-Cz, 10 young and 12 old subjects (Sleep-EDF)
# ============================================================================
X, y, subject = tu.load_sleep_data(subjects=range(10))
X_old, y_old, subject_old = tu.load_sleep_data(subjects=range(60, 72))
n2 = tu.SLEEP_STAGES.index("N2")
fig, ax = plt.subplots(figsize=(4.2, 2.3))
for data, labels_, subjects, color, label in [
    (X, y, subject, PRIMARY, "25-34 years"), (X_old, y_old, subject_old, ACCENT, "85-101 years"),
]:
    for k, s in enumerate(np.unique(subjects)):
        freqs, psd = welch(data[(subjects == s) & (labels_ == n2), 0], fs=100, nperseg=400, axis=-1)
        keep = (freqs >= .5) & (freqs <= 30)
        ax.semilogy(freqs[keep], psd[:, keep].mean(0), color=color, lw=.8, alpha=.8,
                    label=label if k == 0 else None)
ax.axvspan(12, 15, color=RULE, alpha=.3, lw=0)
ax.text(13.5, ax.get_ylim()[1], "spindles", ha="center", va="top", fontsize=9, color=MUTED)
ax.set(xlabel="frequency (Hz)", ylabel="power (µV²/Hz)")
ax.set_title("stage N2, Fpz-Cz, one line per subject", fontsize=10.5, color=MUTED, loc="left")
ax.legend(frameon=False, fontsize=9, loc="lower left")
fig.savefig(OUT / "subject_spectra.pdf")
plt.close(fig)
