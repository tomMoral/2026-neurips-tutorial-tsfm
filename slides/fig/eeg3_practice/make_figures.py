"""Figures of EEG part 3 (in practice), from the CSVs of eeg_probing/ and eeg_multichannel/.

Nothing is recomputed: every number comes from the result files of the probing and
multichannel experiments. Run from the repository root:

    python slides/fig/eeg3_practice/make_figures.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG = Path(__file__).resolve().parents[1]
OUT = Path(__file__).parent
PROBE = FIG / "eeg_probing"
MULTI = FIG / "eeg_multichannel"

# --- Style (slides/fig/make_figures.py, slides/fig/eeg_probing/common.py) ---------
INK, MUTED, PRIMARY, ACCENT, RULE = "#24221d", "#716b5e", "#1f6f50", "#a8680f", "#c4b89a"
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 11.5, "text.color": INK,
    "axes.edgecolor": RULE, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.transparent": True, "savefig.bbox": "tight",
})
COLORS = {"LaBraM": "#3b6fa8", "CBraMod": PRIMARY, "REVE": ACCENT, "Mantis": "#8a4f9e",
          "EEGNet": MUTED, "baseline": INK}
FM = ["LaBraM", "CBraMod", "REVE", "Mantis"]
EEG_FM = ["LaBraM", "CBraMod", "REVE"]


def read(path):
    return pd.read_csv(path)


def per_fold():
    """task -> (dataframe model/fold/score, metric, specialist, chance, higher is better)."""
    sleep = read(PROBE / "results_sleep_staging.csv")
    bci = read(PROBE / "results_bci.csv")
    siena = read(PROBE / "results_siena.csv")
    siena = siena[siena.setting.isin(["unsupervised kNN", "no model"])].rename(columns={"recording": "fold"})
    age = read(PROBE / "results_age_subjectlevel.csv").rename(columns={"MAE": "score", "rep": "fold"})
    return {
        "Sleep staging": (sleep, "balanced accuracy", "EEGNet", 0.2, True),
        "Motor imagery (BCI IV 2a)": (bci, "balanced accuracy", "EEGNet", 0.5, True),
        "Seizure detection": (siena, "AUROC (unsupervised)", "band power", 0.5, True),
        "Age regression": (age, "MAE (years), lower is better", "band power", None, False),
    }


# --- 1. Four tasks, one frozen encoder ---------------------------------------------

def tasks_figure():
    T = per_fold()
    ylims = [(0.6, 0.76), (0.5, 0.95), (0.5, 1.0), (9.0, 21.5)]
    short = ["balanced accuracy", "balanced accuracy", "AUROC (no labels)", "MAE (years) $\\downarrow$"]
    fig, axes = plt.subplots(1, len(T), figsize=(5.8, 2.2))
    for ax, (task, (d, metric, spec, chance, hib)), ylim, ylab in zip(axes, T.items(), ylims, short):
        g = d.groupby("model").score.agg(["mean", "std"])
        x = 2.0 + 0.6 * np.arange(len(EEG_FM))
        for xi, m in zip(x, EEG_FM):
            ax.errorbar(xi, g.loc[m, "mean"], g.loc[m, "std"], fmt="o", ms=6.5, color=COLORS[m], lw=1.1,
                        capsize=2.5)
        v = g.loc[spec, "mean"]
        ax.axhline(v, color=INK, ls="--", lw=1)
        label = spec.replace(" ", "\n") if spec == "band power" else spec
        ax.annotate(label, (-0.25, v), xytext=(0, 2), textcoords="offset points", ha="left", va="bottom",
                    fontsize=8.5, color=INK, linespacing=0.9)
        if not hib:
            ax.axhline(g.loc["mean age", "mean"], color=MUTED, ls=":", lw=0.8)
            ax.annotate("mean age", (-0.25, g.loc["mean age", "mean"]), xytext=(0, 2),
                        textcoords="offset points", ha="left", va="bottom", fontsize=8.5, color=MUTED)
        ax.set_ylim(*ylim)
        ax.set_title({"Motor imagery (BCI IV 2a)": "Motor imagery", "Seizure detection": "Seizures",
                      "Age regression": "Brain age"}.get(task, task), fontsize=11, color=PRIMARY)
        ax.set_ylabel(ylab, fontsize=10)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_xlim(-0.3, 3.6)
        ax.tick_params(axis="y", labelsize=9.5)
    h = [plt.Line2D([], [], marker="o", ls="", color=COLORS[m], ms=6, label=m) for m in EEG_FM]
    h += [plt.Line2D([], [], color=INK, ls="--", lw=1, label="best task-specific baseline")]
    fig.legend(handles=h, frameon=False, fontsize=10, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.8)
    fig.savefig(OUT / "tasks.pdf")
    plt.close(fig)


# --- 1b. Knowing the problem: the classic alignment of each task -----------------------

def alignment_figure():
    """BCI: Euclidean alignment (leave one subject out). Sleep: CMMN, trained on 10 young, tested on >= 65 y."""
    EMB = FIG / "eeg_embeddings"
    bci_raw = read(PROBE / "results_bci_noalign.csv").groupby("model").score.mean()
    bci_ea = read(PROBE / "results_bci.csv").groupby("model").score.mean()

    def old(path):
        d = read(path)
        d = d[d.age >= 65]
        d["model"] = d.model.str.replace(" + probe", "").str.replace(" end-to-end", "")
        return d.groupby(["model", "split"]).bacc.mean().groupby("model").mean()

    sl_raw, sl_cmmn = old(EMB / "age_curve.csv"), old(EMB / "age_curve_cmmn.csv")
    panels = [("Motor imagery, + Euclidean alignment", bci_raw, bci_ea, ["CSP + LDA", "EEGNet", *EEG_FM],
               "leave one subject out"),
              ("Sleep (65+ years), + CMMN", sl_raw, sl_cmmn, ["EEGNet", *EEG_FM],
               "train young, test old")]
    colors = {**COLORS, "CSP + LDA": INK}
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.1))
    rows = []
    for ax, (title, raw, aligned, order, sub) in zip(axes, panels):
        order = order[::-1]
        for y, m in enumerate(order):
            c = colors[m]
            a, b = raw[m], aligned[m]
            ax.annotate("", xy=(b, y), xytext=(a, y),
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=1.4, shrinkA=4, shrinkB=4))
            ax.plot(a, y, "o", ms=6.5, mfc="white", mec=c, mew=1.5, zorder=3)
            ax.plot(b, y, "o", ms=6.5, color=c, zorder=3)
            d = 100 * (b - a)
            ax.text(max(a, b) + 0.014, y, f"{d:+.0f} pts", va="center", fontsize=10, color=c,
                    fontweight="bold" if abs(d) >= 5 else "normal")
            rows.append(dict(panel=title, model=m, raw=a, aligned=b))
        ax.set_yticks(range(len(order)), order, fontsize=10)
        for t, m in zip(ax.get_yticklabels(), order):
            t.set_color(colors[m])
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_title(title, fontsize=11, color=PRIMARY)
        ax.set_xlabel("balanced accuracy", fontsize=10)
        ax.tick_params(axis="x", labelsize=9.5)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        lo, hi = min(raw[order].min(), aligned[order].min()), max(raw[order].max(), aligned[order].max())
        ax.set_xlim(lo - 0.02, hi + 0.09)
    h1 = plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.4, ms=6, label="no alignment (FM papers)")
    h2 = plt.Line2D([], [], marker="o", ls="", color=INK, ms=6, label="+ classic alignment")
    fig.legend(handles=[h1, h2], frameon=False, fontsize=10, ncol=2, loc="lower center", bbox_to_anchor=(0.55, -0.03))
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=2.5)
    fig.savefig(OUT / "alignment.pdf")
    plt.close(fig)
    print(pd.DataFrame(rows).round(3).to_string())


# --- 2. Spatial attention: all electrodes at once vs one at a time -------------------

def spatial_figure():
    bci = read(MULTI / "results_single_channel.csv")
    bci = bci[(bci.alignment == "no EA") & (bci.evaluation == "cross")]
    phy = read(MULTI / "results_singlechannel_physionet.csv")
    phy = phy[phy.alignment == "no EA"]
    panels = [("BCI IV 2a", bci), ("PhysioNet MI", phy)]
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.0), sharey=True)
    order = EEG_FM
    rows = []
    for ax, (title, d) in zip(axes, panels):
        g = d.groupby(["model", "mode"]).accuracy.mean()
        for y, m in enumerate(order):
            c = COLORS[m]
            s = g[(m, "single-channel")]
            mu = g[(m, "multichannel")]
            ax.annotate("", xy=(mu, y), xytext=(s, y),
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=1.4, shrinkA=4, shrinkB=4))
            ax.plot(s, y, "o", ms=7, mfc="white", mec=c, mew=1.6, zorder=3)
            ax.plot(mu, y, "o", ms=7, color=c, zorder=3)
            delta = 100 * (mu - s)
            ax.text(max(mu, s) + 0.012, y, f"{delta:+.0f} pts", va="center", fontsize=10, color=c,
                    fontweight="bold" if abs(delta) >= 5 else "normal")
            rows.append(dict(dataset=title, model=m, single=s, multi=mu))
        ax.axvline(0.5, color=MUTED, ls=":", lw=0.8)
        ax.set_xlim(0.49, 0.86)
        ax.set_title(title, fontsize=11, color=PRIMARY)
        ax.set_xlabel("balanced accuracy, left vs right", fontsize=10)
        ax.tick_params(labelsize=9.5)
    axes[0].set_yticks(range(len(order)), order)
    for t, m in zip(axes[0].get_yticklabels(), order):
        t.set_color(COLORS[m])
    axes[0].set_ylim(-0.9, len(order) - 0.4)
    h1 = plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.4, ms=6, label="one electrode at a time")
    h2 = plt.Line2D([], [], marker="o", ls="", color=INK, ms=6, label="all electrodes at once")
    fig.legend(handles=[h1, h2], frameon=False, fontsize=10, ncol=2, loc="lower center", bbox_to_anchor=(0.55, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=1.5)
    fig.savefig(OUT / "spatial_attention.pdf")
    plt.close(fig)
    print(pd.DataFrame(rows).round(3).to_string())


# --- 3. Which block to probe, chosen on validation ----------------------------------

def depth_figure():
    c = read(PROBE / "val_layer_curves.csv")
    s = read(PROBE / "val_layer_summary.csv").set_index(["task", "model"])
    eegnet = {"sleep staging": read(PROBE / "results_sleep_staging.csv"),
              "motor imagery": read(PROBE / "results_bci.csv")}
    panels = [("sleep staging", "Sleep staging"),
              ("motor imagery", "Motor imagery")]
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.3))
    for ax, (task, title) in zip(axes, panels):
        for m in EEG_FM:
            r = c[(c.task == task) & (c.model == m)].sort_values("layer")
            n = r.n_layers.iloc[0]
            ax.plot(r.layer / n, r.test, "-", lw=1.3, color=COLORS[m], alpha=0.9, label=m)
            row = s.loc[(task, m)]
            ax.plot(row.val_layer / n, row.test_at_val_layer, "*", ms=11, color=COLORS[m], mec="white", mew=0.6,
                    zorder=4)
            ax.plot(1, row.last_test, "o", ms=5, mfc="white", mec=COLORS[m], mew=1.3, zorder=4)
        e = eegnet[task]
        v = e[e.model == "EEGNet"].score.mean()
        ax.axhline(v, color=COLORS["EEGNet"], ls="--", lw=1.2)
        ax.annotate("EEGNet", (1.0, v), xytext=(0, 2), textcoords="offset points", fontsize=8.5,
                    color=COLORS["EEGNet"], va="bottom", ha="right")
        ax.set_title(title, fontsize=11, color=PRIMARY)
        ax.set_xlabel("relative depth (0 = input, 1 = last)", fontsize=10)
        ax.set_ylabel("balanced accuracy", fontsize=10)
        ax.tick_params(labelsize=9.5)
        lo = min(c[(c.task == task) & c.model.isin(EEG_FM)].test.quantile(0.04), v)
        hi = max(c[(c.task == task) & c.model.isin(EEG_FM)].test.max(), v)
        ax.set_ylim(lo - 0.02, hi + 0.02)
    h = [plt.Line2D([], [], color=COLORS[m], lw=1.6, label=m) for m in EEG_FM]
    h += [plt.Line2D([], [], color=COLORS["EEGNet"], lw=1.2, ls="--", label="EEGNet (trained)"),
          plt.Line2D([], [], marker="*", ls="", color=INK, ms=9, label="block chosen on validation"),
          plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=5, label="last block")]
    fig.legend(handles=h, frameon=False, fontsize=10, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.04),
               columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=1.5)
    fig.savefig(OUT / "depth.pdf")
    plt.close(fig)
    g = (s.test_at_val_layer - s.last_test).mul(100).round(1).rename("gain (pts)")
    print(pd.concat([s[["val_layers", "n_blocks", "test_at_val_layer", "last_test"]], g], axis=1).to_string())


# --- 4. How many labelled subjects ----------------------------------------------------

def efficiency_figure():
    sl = read(PROBE / "results_efficiency_sleep.csv")
    bc = read(PROBE / "results_efficiency_bci.csv")
    bc = bc.groupby(["model", "n_subjects", "draw"]).score.mean().reset_index()  # mean over the 9 test subjects
    panels = [("Sleep staging", sl, None, 0.2),
              ("Motor imagery", bc, "Riemann", 0.5)]
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.1))
    for ax, (title, d, base, chance) in zip(axes, panels):
        g = d.groupby(["model", "n_subjects"]).score.mean().unstack(0)
        ns = g.index.values
        for m in EEG_FM:
            ax.plot(ns, g[m], "-o", ms=3, lw=1.3, color=COLORS[m], alpha=0.9, label=m)
        ax.plot(ns, g["EEGNet"], "-s", ms=3.5, lw=2, color=MUTED, label="EEGNet")
        if base is not None:
            ax.plot(ns, g[base], "--^", ms=3.5, lw=1.4, color=INK, label=base)
        ax.axhline(chance, color=MUTED, ls=":", lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.minorticks_off()
        ax.set_xlabel("labelled training subjects", fontsize=10)
        ax.set_ylabel("balanced accuracy", fontsize=10)
        ax.tick_params(labelsize=9.5)
        ax.set_title(title, fontsize=11, color=PRIMARY)
        gap = (g[EEG_FM].mean(axis=1) - g["EEGNet"]).mul(100).round(1)
        print(title, "mean FM - EEGNet (pts):", gap.to_dict())
    # The low-label gap on sleep
    ax = axes[0]
    g = sl.groupby(["model", "n_subjects"]).score.mean().unstack(0)
    ax.axvspan(0.85, 2.3, color=PRIMARY, alpha=0.07, lw=0)
    ax.text(1.4, 0.71, "FMs ahead\nof EEGNet", ha="center", va="top", fontsize=9, color=INK)
    ax.set_ylim(0.35, 0.74)
    axes[1].set_ylim(0.5, 0.86)
    h = [plt.Line2D([], [], color=COLORS[m], marker="o", ms=3, lw=1.3, label=m) for m in EEG_FM]
    h += [plt.Line2D([], [], color=MUTED, marker="s", ms=3.5, lw=2, label="EEGNet"),
          plt.Line2D([], [], color=INK, marker="^", ms=3.5, lw=1.4, ls="--", label="Riemann (MI)")]
    fig.legend(handles=h, frameon=False, fontsize=10, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.04), columnspacing=0.8, handlelength=1.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=1.5)
    fig.savefig(OUT / "label_efficiency.pdf")
    plt.close(fig)


# --- 4b. Few labelled subjects, with and without alignment ----------------------------

def align_efficiency_figure():
    d = read(PROBE / "results_align_efficiency.csv")
    d = d[d.task == "motor imagery"]
    g = d.groupby(["alignment", "model", "n_subjects", "draw"]).score.mean()  # mean over the 9 test subjects
    g = g.groupby(["alignment", "model", "n_subjects"]).mean()
    colors = {**COLORS, "CSP + LDA": INK}
    order = ["EEGNet", "CSP + LDA", *EEG_FM]
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.1), sharey=True)
    for ax, (al, title) in zip(axes, [("none", "Raw signals (FM recipe)"),
                                      ("aligned", "+ Euclidean alignment")]):
        for m in order:
            r = g.loc[(al, m)]
            ax.plot(r.index, r.values, "-s" if m == "EEGNet" else ("--^" if m == "CSP + LDA" else "-o"),
                    ms=3.5, lw=2 if m in ("EEGNet", "CSP + LDA") else 1.3, color=colors[m], label=m)
        ax.axhline(0.5, color=MUTED, ls=":", lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
        ax.minorticks_off()
        ax.set_xlabel("labelled training subjects", fontsize=10)
        ax.set_title(title, fontsize=11, color=PRIMARY)
        ax.tick_params(labelsize=9.5)
    axes[0].set_ylabel("balanced accuracy", fontsize=10)
    axes[0].set_ylim(0.5, 0.87)
    h = [plt.Line2D([], [], color=colors[m], marker="s" if m == "EEGNet" else ("^" if m == "CSP + LDA" else "o"),
                    ms=3.5, ls="--" if m == "CSP + LDA" else "-", lw=1.5, label=m) for m in order]
    fig.legend(handles=h, frameon=False, fontsize=10, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.04), columnspacing=0.8, handlelength=1.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=1.5)
    fig.savefig(OUT / "align_efficiency.pdf")
    plt.close(fig)
    print(g.unstack("n_subjects").round(3).to_string())


# --- 5. Mantis (generic TSFM) next to the three EEG FMs, same panels as figure 1 -----

def mantis_figure():
    """Same four panels as tasks.pdf, with the two Mantis on the right of each panel.

    EEG FMs are drawn muted. MantisV2 (pretrained on synthetic series, the one of the slides) is the
    filled diamond; Mantis V1 (Mantis-8M, pretrained on real series) the open one, from
    eeg_probing/results_mantis_versions.csv (same protocol, same folds). MultiRocket (random
    convolution kernels, no pretraining) on the left, from eeg_probing/results_multirocket.csv."""
    T = per_fold()
    v1 = read(PROBE / "results_mantis_versions.csv").query("model == 'Mantis-8M'")
    mr = read(PROBE / "results_multirocket.csv").query("model == 'MultiRocket'")
    v1_task = {"Sleep staging": "sleep staging", "Motor imagery (BCI IV 2a)": "motor imagery",
               "Seizure detection": "seizure detection (AUROC)", "Age regression": "age regression (MAE)"}
    ylims = [(0.6, 0.76), (0.5, 0.95), (0.5, 1.0), (9.0, 21.5)]
    short = ["balanced accuracy", "balanced accuracy", "AUROC (no labels)", "MAE (years) $\\downarrow$"]
    xs = {"MultiRocket": 1.4, "LaBraM": 2.1, "CBraMod": 2.6, "REVE": 3.1, "Mantis V1": 3.8, "Mantis": 4.4}
    eeg_c, c = "#9c968a", COLORS["Mantis"]
    fig, axes = plt.subplots(1, len(T), figsize=(6.4, 2.3))
    for ax, (task, (d, metric, spec, chance, hib)), ylim, ylab in zip(axes, T.items(), ylims, short):
        g = d.groupby("model").score.agg(["mean", "std"])
        g.loc["Mantis V1"] = v1[v1.task == v1_task[task]].score.agg(["mean", "std"])
        g.loc["MultiRocket"] = mr[mr.task == v1_task[task]].score.agg(["mean", "std"])
        ax.errorbar(xs["MultiRocket"], g.loc["MultiRocket", "mean"], g.loc["MultiRocket", "std"], fmt="s", ms=5.5,
                    color=ACCENT, lw=1.1, capsize=2.5, zorder=3)
        for m in EEG_FM:
            ax.errorbar(xs[m], g.loc[m, "mean"], g.loc[m, "std"], fmt="o", ms=5, color=eeg_c, lw=1, capsize=2)
        ax.errorbar(xs["Mantis V1"], g.loc["Mantis V1", "mean"], g.loc["Mantis V1", "std"], fmt="D", ms=6,
                    color=c, mfc="white", mew=1.3, lw=1.1, capsize=2.5, zorder=3)
        ax.errorbar(xs["Mantis"], g.loc["Mantis", "mean"], g.loc["Mantis", "std"], fmt="D", ms=6.5, color=c,
                    lw=1.3, capsize=2.5, zorder=3)
        v = g.loc[spec, "mean"]
        ax.axhline(v, color=INK, ls="--", lw=0.9)
        label = spec.replace(" ", "\n") if spec == "band power" else spec
        ax.annotate(label, (-0.25, v), xytext=(0, 2), textcoords="offset points", ha="left", va="bottom",
                    fontsize=8.5, color=INK, linespacing=0.9)
        if not hib:
            ax.axhline(g.loc["mean age", "mean"], color=MUTED, ls=":", lw=0.8)
            ax.annotate("mean age", (-0.25, g.loc["mean age", "mean"]), xytext=(0, 2),
                        textcoords="offset points", ha="left", va="bottom", fontsize=8.5, color=MUTED)
        ax.set_ylim(*ylim)
        ax.set_title({"Motor imagery (BCI IV 2a)": "Motor imagery", "Seizure detection": "Seizures",
                      "Age regression": "Brain age"}.get(task, task), fontsize=11, color=PRIMARY)
        ax.set_ylabel(ylab, fontsize=10)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_xlim(-0.3, 4.8)
        ax.tick_params(axis="y", labelsize=9.5)
        means = g.loc[EEG_FM, "mean"]
        print(f"{task}: MantisV2 {g.loc['Mantis', 'mean']:.3f}, Mantis V1 {g.loc['Mantis V1', 'mean']:.3f}, "
              f"MultiRocket {g.loc['MultiRocket', 'mean']:.3f}, "
              f"best EEG FM {(means.max() if hib else means.min()):.3f} ({means.idxmax() if hib else means.idxmin()})")
    h = [plt.Line2D([], [], marker="s", ls="", color=ACCENT, ms=5, label="MultiRocket (no pretraining)"),
         plt.Line2D([], [], marker="o", ls="", color=eeg_c, ms=5, label="EEG FMs"),
         plt.Line2D([], [], marker="D", ls="", color=c, mfc="white", mew=1.3, ms=6, label="Mantis V1 (real series)"),
         plt.Line2D([], [], marker="D", ls="", color=c, ms=6, label="Mantis V2 (synthetic)"),
         plt.Line2D([], [], color=INK, ls="--", lw=0.9, label="best baseline")]
    fig.legend(handles=h, frameon=False, fontsize=9.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.1),
               handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.14, 1, 1), w_pad=0.8)
    fig.savefig(OUT / "mantis_vs_eeg_fm.pdf")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    figs = [tasks_figure, alignment_figure, spatial_figure, depth_figure, efficiency_figure,
            align_efficiency_figure, mantis_figure]
    for f in figs:
        if len(sys.argv) == 1 or f.__name__ in sys.argv[1:]:
            f()
