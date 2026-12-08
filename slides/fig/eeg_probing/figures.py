"""Tables and figures of the probing experiments, from the CSVs next to this file.

    python slides/fig/eeg_probing/figures.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import common as cm  # noqa: E402

OUT = cm.OUT
FM = cm.FM


def read(name):
    p = OUT / name
    return pd.read_csv(p) if p.exists() else None


# --- Summary table and figure ----------------------------------------------------------

def tasks():
    """task -> (per-fold dataframe with model/score, metric, baseline name, chance, higher is better)."""
    out = {}
    d = read("results_sleep_staging.csv")
    if d is not None:
        out["Sleep staging\n(Sleep-EDF, 76 subj.)"] = (d, "balanced accuracy", ["EEGNet", "band power"], 0.2, True)
    d = read("results_bci.csv")
    if d is not None:
        out["Motor imagery L/R\n(BCI IV 2a, LOSO)"] = (d, "balanced accuracy", ["Riemann", "EEGNet"], 0.5, True)
    d = read("results_siena.csv")
    if d is not None:
        d = d[d.setting.isin(["unsupervised kNN", "no model"])]
        out["Seizure detection\n(Siena, unsupervised)"] = (d.rename(columns={"recording": "fold"}), "AUROC", ["band power", "std"], 0.5,
                                                          True)
    d = read("results_age.csv")
    if d is not None:
        out["Age regression\n(Sleep-EDF, 76 subj.)"] = (d.rename(columns={"MAE": "score", "rep": "fold"}),
                                                       "MAE (years)", ["band power"], None, False)
    return out


def summary_table():
    rows = []
    for task, (d, metric, base, chance, hib) in tasks().items():
        g = d.groupby("model").score.agg(["mean", "std", "count"])
        for m, r in g.iterrows():
            rows.append(dict(task=task.replace("\n", " "), metric=metric, model=m, mean=r["mean"], std=r["std"],
                             n=int(r["count"])))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary.csv", index=False, float_format="%.3f")
    wide = df.assign(v=df["mean"].map("{:.3f}".format) + " ± " + df["std"].map("{:.3f}".format))
    print(wide.pivot(index="model", columns="task", values="v").to_string())
    a = read("results_age.csv")
    if a is not None:
        print("\nage R2\n", a.groupby("model").R2.agg(["mean", "std"]).round(3))
    return df


def summary_figure():
    T = tasks()
    if not T:
        return
    fig, axes = plt.subplots(1, len(T), figsize=(2.15 * len(T), 2.4))
    axes = np.atleast_1d(axes)
    for ax, (task, (d, metric, base, chance, hib)) in zip(axes, T.items()):
        g = d.groupby("model").score.agg(["mean", "std"])
        x = np.arange(len(FM))
        for xi, m in zip(x, FM):  # points and error bars: the axes do not start at zero
            ax.errorbar(xi, g.loc[m, "mean"], g.loc[m, "std"], fmt="o", ms=7, color=cm.COLORS[m], lw=1.2, capsize=2.5)
        for name, ls in zip(base, ["--", (0, (1, 1.5))]):
            v = g.loc[name, "mean"]
            ax.axhline(v, color=cm.INK, ls=ls, lw=1)
            first = ls == "--"
            ax.text(len(FM) - 0.45 if first else -0.45, v,
                    name.replace("band power", "band power" + (" kNN" if "Seizure" in task else "")),
                    ha="right" if first else "left", va="bottom", fontsize=6.5, color=cm.INK)
        b = max(g.loc[base, "mean"])
        if chance is not None:
            ax.axhline(chance, color=cm.MUTED, ls=":", lw=1)
        if not hib and "mean age" in g.index:
            ax.axhline(g.loc["mean age", "mean"], color=cm.MUTED, ls=":", lw=1)
            ax.text(-0.4, g.loc["mean age", "mean"], "predict the mean", ha="left", va="bottom", fontsize=7,
                    color=cm.MUTED)
        ax.set_title(task, fontsize=8.5, color=cm.PRIMARY)
        ax.set_ylabel(metric + ("" if hib else ", lower is better"), fontsize=8)
        ax.set_xticks(x, FM, rotation=35, fontsize=7.5)
        ax.set_xlim(-0.6, len(FM) - 0.4)
        if hib:
            vals = list(g.loc[FM, "mean"]) + list(g.loc[base, "mean"])
            lo = max(chance - 0.02, min(vals) - 0.12)
            hi = max(g.loc[FM, "mean"] + g.loc[FM, "std"].fillna(0)).max() if False else max(vals) + 0.1
            ax.set_ylim(lo, min(1.02, hi))
        else:
            ax.set_ylim(0, g["mean"].max() * 1.25)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(OUT / "tasks_summary.pdf")
    plt.close(fig)


# --- Label efficiency -------------------------------------------------------------------

def efficiency_figure():
    panels = []
    d = read("results_efficiency_sleep.csv")
    if d is not None:
        panels.append(("Sleep staging (20 fixed test subjects)", d, ["band power"], 0.2))
    d = read("results_efficiency_bci.csv")
    if d is not None:
        d = d.groupby(["model", "n_subjects", "draw"]).score.mean().reset_index()  # mean over the 3 test folds
        panels.append(("Motor imagery (3 x 3 test subjects)", d, ["Riemann", "CSP + LDA"], 0.5))
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 2.6))
    axes = np.atleast_1d(axes)
    styles = {"EEGNet": dict(color=cm.MUTED, ls="-", marker="s"), "band power": dict(color=cm.INK, ls="--", marker="^"),
              "Riemann": dict(color=cm.INK, ls="--", marker="^"), "CSP + LDA": dict(color=cm.INK, ls=":", marker="v")}
    for ax, (title, d, bases, chance) in zip(axes, panels):
        g = d.groupby(["model", "n_subjects"]).score.agg(["mean", "std"]).reset_index()
        for m in [*FM, "EEGNet", *bases]:
            r = g[g.model == m]
            if r.empty:
                continue
            st = styles.get(m, dict(color=cm.COLORS.get(m), ls="-", marker="o"))
            ax.plot(r.n_subjects, r["mean"], label=m, lw=1.6 if m in FM else 1.2, ms=3.5, **st)
            ax.fill_between(r.n_subjects, r["mean"] - r["std"].fillna(0), r["mean"] + r["std"].fillna(0),
                            color=st["color"], alpha=0.12, lw=0)
        ax.axhline(chance, color=cm.MUTED, ls=":", lw=0.8)
        ax.set_xscale("log", base=2)
        ns = sorted(d.n_subjects.unique())
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.set(xlabel="labelled training subjects", ylabel="balanced accuracy")
        ax.set_title(title, fontsize=9, color=cm.PRIMARY)
    handles = {}
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles.values(), handles.keys(), frameon=False, fontsize=7.5, ncol=len(handles), loc="lower center")
    fig.savefig(OUT / "label_efficiency.pdf")
    plt.close(fig)


# --- Layers -------------------------------------------------------------------------------

def layers_table():
    panels = []
    d = read("results_layers_sleep.csv")
    if d is not None:
        panels.append(("Sleep staging", d[d.task == "sleep staging"], "balanced accuracy", True))
    d2 = read("results_layers_bci.csv")
    if d2 is not None:
        panels.append(("Motor imagery (BCI IV 2a)", d2, "balanced accuracy", True))
    if d is not None:
        panels.append(("Age regression", d[d.task == "age regression"], "MAE (years)", False))
    rows = []
    for title, d, metric, hib in panels:
        g = d.groupby(["model", "layer", "n_layers"]).score.mean().reset_index()
        for m, r in g.groupby("model"):
            best = r.loc[r.score.idxmax() if hib else r.score.idxmin()]
            last = r[r.layer == r.layer.max()].iloc[0]
            rows.append(dict(task=title, model=m, n_blocks=int(last.n_layers), best_layer=int(best.layer),
                             best=best.score, last=last.score, embedding=r[r.layer == 0].score.iloc[0]))
    t = pd.DataFrame(rows)
    if len(t):
        t.to_csv(OUT / "layers_best_vs_last.csv", index=False, float_format="%.3f")
        print(t.round(3).to_string())
    return panels


def layers_figure():
    panels = layers_table()
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 2.5))
    axes = np.atleast_1d(axes)
    for ax, (title, d, metric, hib) in zip(axes, panels):
        g = d.groupby(["model", "layer", "n_layers"]).score.mean().reset_index()
        for m in FM:
            r = g[g.model == m]
            if r.empty:
                continue
            depth = r.layer / r.n_layers
            ax.plot(depth, r.score, "-o", ms=2.5, lw=1.4, color=cm.COLORS[m], label=f"{m} ({int(r.n_layers.iloc[0])})")
            best = r.score.idxmax() if hib else r.score.idxmin()
            ax.plot(depth[best], r.score[best], "*", ms=8, color=cm.COLORS[m], mec="white", mew=0.5)
        if "Mantis" in g.model.values:
            r = g[g.model == "Mantis"]
            ax.axvline(3 / r.n_layers.iloc[0], color=cm.COLORS["Mantis"], ls=":", lw=0.8)
        ax.set(xlabel="relative depth", ylabel=metric + ("" if hib else ", lower is better"))
        lo, hi = ax.get_ylim()
        floor = g.score.quantile(0.03) if hib else lo
        if hib and g.score.min() < floor - 0.05:  # one outlier (REVE embedding) off the axis
            ax.set_ylim(floor - 0.03, hi)
            out = g[g.score < floor - 0.03]
            for _, r in out.iterrows():
                ax.annotate(f"{r.model} embedding: {r.score:.2f}", (r.layer / r.n_layers, floor - 0.03),
                            xytext=(4, 2), textcoords="offset points", fontsize=6.5, color=cm.COLORS[r.model])
        ax.set_title(title, fontsize=9, color=cm.PRIMARY)
    axes[0].legend(frameon=False, fontsize=7, title="(blocks)", title_fontsize=7)
    fig.text(0.5, -0.02, "0 = patch embedding, 1 = last block; star: best block; dotted: Mantis block 3 "
             "(its advised zero-shot layer)", ha="center", fontsize=7, color=cm.MUTED)
    fig.tight_layout()
    fig.savefig(OUT / "layers.pdf")
    plt.close(fig)


if __name__ == "__main__":
    summary_table()
    summary_figure()
    efficiency_figure()
    layers_figure()
