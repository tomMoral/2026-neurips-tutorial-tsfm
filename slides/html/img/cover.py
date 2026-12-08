"""Cover figures: a week of Sébastopol bikes flowing into an EEG-like trace, and the QR codes of the repo and of the benchmark."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import segno

HERE = Path(__file__).parent
GREEN, OCHRE = "#1f6f50", "#a8680f"

week = np.array(json.load(open(HERE / "sebastopol_week.json"))["week"])
bikes = week / week.max()
# Decorative EEG-like trace: alpha bursts over 1/f noise, same height as the bikes
rng = np.random.default_rng(3)
n = 900
t = np.arange(n) / 250
pink = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) / np.maximum(np.arange(n // 2 + 1), 1) ** 0.6)
eeg = pink / pink.std() * 0.08 + 0.2 * np.sin(2 * np.pi * 10 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.4 * t))
eeg = 0.5 + eeg / (2.2 * np.abs(eeg).max())

x_bikes = np.linspace(0, 1, len(bikes))
x_eeg = np.linspace(1.04, 2.0, n)
fig, ax = plt.subplots(figsize=(12, 0.72))
ax.plot(x_bikes, bikes, color=GREEN, lw=1.6, solid_capstyle="round")
ax.plot(x_eeg, eeg, color=OCHRE, lw=1.0)
ax.set_xlim(0, 2)
ax.set_ylim(-0.05, 1.05)
ax.axis("off")
fig.subplots_adjust(0, 0, 1, 1)
fig.savefig(HERE / "cover_strip.svg", transparent=True)

segno.make("https://github.com/tomMoral/2026-neurips-tutorial-tsfm", error="m").save(
    HERE / "repo_qr.svg", scale=4, border=0, dark=GREEN, light=None)
segno.make("https://github.com/benchopt/benchmark_tsfm", error="m").save(
    HERE / "benchmark_qr.svg", scale=4, border=0, dark=GREEN, light=None)
