"""Stage accuracy against age, on all the subjects of Sleep-EDF (night 1, 76 subjects, 25-101 y).

A stage classifier is trained on 10 of the 20 young subjects (25-34 y) and tested on the
10 other young ones and on every older subject (50-60, 66-74, 85-101 y), 10 random splits:
EEGNet end-to-end, EEGNet frozen + linear probe, and linear probes on the frozen LaBraM,
CBraMod, REVE, Mantis embeddings (representations of embeddings.py / age_shift.py).
Per test subject: balanced accuracy, recall of each stage, median margin of N3 (logit of
N3 minus the best other, on true N3 epochs).

With ``cmmn``, the signals are first mapped by CMMN (one filter per subject) to the
barycentre of the spectra of the 20 young subjects (the old ones are never in the
reference; the young test subjects are, without their labels).

Run from the repository root, with the ml-time-series environment:

    python slides/fig/eeg_embeddings/age_curve.py [cmmn]
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import ShuffleSplit

sys.path.insert(0, str(Path(__file__).parent))
import embeddings as E  # noqa: E402
import age_shift as A  # noqa: E402
import why_robust as W  # noqa: E402

tu, OUT, CACHE, SEED = E.tu, E.OUT, E.CACHE, E.SEED
STAGES = list(tu.SLEEP_STAGES)
N3 = STAGES.index("N3")
N_SPLITS = 10
BINS = [(25, 34, "25-34"), (50, 60, "50-60"), (65, 75, "66-74"), (85, 101, "85-101")]
MODELS = ["EEGNet end-to-end", "EEGNet frozen + probe", *[f"{m} + probe" for m in A.FM]]


def ages():
    from mne.datasets.sleep_physionet import _utils

    d = pd.read_csv(_utils.AGE_SLEEP_RECORDS)
    d = d[(d.night == 1) & (d["record type"] == "PSG")]
    return dict(zip(d.subject, d.age))


def load_all():
    """Night 1 of every subject: the 20 of embeddings.py from its cache, the others loaded and embedded."""
    path = CACHE / "all_night1.npz"
    age = ages()
    X0, y0, s0, n0 = E.load_data()
    first = n0 == 1
    known = np.unique(s0[first])
    new = sorted(set(age) - set(known))
    if path.exists():
        d = np.load(path)
        Xn, yn, sn = d["X"], d["y"], d["subject"]
    else:
        Xn, yn, sn, _ = E.load_sleep_nights(new, recording=(1,))
        np.savez(path, X=Xn, y=yn, subject=sn)
    feats = {}
    for m in A.FM:
        p = CACHE / f"all_night1_{m}.npy"
        if not p.exists():
            np.save(p, W.embed(m, Xn))
        feats[m] = np.concatenate([E.variants_cached(m, None, "raw")[A.CHOSEN[m]][first], np.load(p)])
    X = np.concatenate([X0[first], Xn])
    y = np.concatenate([y0[first], yn])
    subject = np.concatenate([s0[first], sn])
    return X, y, subject, np.array([age[s] for s in subject]), feats


def margin_n3(L, y, mask):
    L = L[mask & (y == N3)]
    if len(L) == 0:
        return np.nan
    other = np.delete(L, N3, axis=1).max(1)
    return np.median(L[:, N3] - other)


VARIANT = sys.argv[1] if len(sys.argv) > 1 else "raw"
SUFFIX = "" if VARIANT == "raw" else f"_{VARIANT}"


def cmmn_all(X, subject, age):
    path = CACHE / "all_night1_X_cmmn.npy"
    if not path.exists():
        np.save(path, tu.cmmn(X, subject, reference=np.unique(subject[age <= 34])).astype(np.float32))
    return np.load(path, mmap_mode="r")


def main():
    X, y, subject, age, feats = load_all()
    if VARIANT == "cmmn":
        X = cmmn_all(X, subject, age)
        for m in A.FM:
            p = CACHE / f"all_night1_cmmn_{m}.npy"
            if not p.exists():
                np.save(p, W.embed(m, X))
                print(f"embedded {m}", flush=True)
            feats[m] = np.load(p)
    print(f"{len(np.unique(subject))} subjects, {len(y)} epochs", flush=True)
    print(pd.crosstab(pd.cut(age, [20, 40, 62, 80, 105]), y), flush=True)
    young_subj = np.unique(subject[age <= 34])
    rows = []
    for k, (tr, _) in enumerate(ShuffleSplit(N_SPLITS, test_size=0.5, random_state=0).split(young_subj)):
        train = np.isin(subject, young_subj[tr])
        pred, Z_eeg = eegnet(X, y, train, k)
        out = {"EEGNet end-to-end": (pred, None)}
        for name, Z in {"EEGNet frozen + probe": Z_eeg, **{f"{m} + probe": feats[m] for m in A.FM}}.items():
            p = E.probe().fit(Z[train], y[train])
            out[name] = (p.predict(Z), p.decision_function(Z))
        for s in np.unique(subject[~train]):
            m = subject == s
            for name, (p, L) in out.items():
                r = {"split": k, "subject": s, "age": age[m][0], "model": name,
                     "bacc": balanced_accuracy_score(y[m], p[m]), "n N3": (y[m] == N3).sum(),
                     "margin N3": margin_n3(L, y, m) if L is not None else np.nan}
                rec = recall_score(y[m], p[m], labels=range(len(STAGES)), average=None, zero_division=np.nan)
                present = np.isin(range(len(STAGES)), y[m])
                r.update({f"recall {st}": v if ok else np.nan for st, v, ok in zip(STAGES, rec, present)})
                rows.append(r)
        print(f"split {k} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"age_curve{SUFFIX}.csv", index=False, float_format="%.4f")
    report(df)
    figure(df)


def eegnet(X, y, train, k):
    path = CACHE / f"agecurve_eegnet{SUFFIX}_{k}.npz"
    if path.exists():
        d = np.load(path)
        return d["pred"], d["Z"]
    pred, Z = A.eegnet_split(X, y, train, f"agecurve_tmp")
    (CACHE / "age_eegnet_agecurve_tmp.npz").rename(path)
    return pred, Z


def with_bins(df):
    df = df.copy()
    df["group"] = pd.cut(df.age, [b[0] - 1 for b in BINS] + [BINS[-1][1]], labels=[b[2] for b in BINS])
    return df.dropna(subset=["group"])


def report(df):
    d = with_bins(df)
    # per subject: average over the splits where it is tested, then over subjects of the group
    per = d.groupby(["model", "group", "subject"], observed=True).mean(numeric_only=True).reset_index()
    cols = ["bacc", "recall W", "recall N1", "recall N2", "recall N3", "recall REM", "margin N3"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        for c in cols:
            t = per.pivot_table(index="model", columns="group", values=c, observed=True).reindex(MODELS)
            print(f"\n{c} (mean over subjects)\n", t.round(2))
        sub = per.groupby(["model", "group"], observed=True).size().unstack()
        print("\nsubjects per group\n", sub.iloc[0])
        # slope of the accuracy with age among the 50-101 y, per split
        sl = d[d.age >= 50].groupby(["model", "split"]).apply(lambda g: np.polyfit(g.age, g.bacc, 1)[0] * 10)
        print("\nbalanced acc per decade, 50-101 y (mean ± std over splits)\n",
              sl.groupby("model").agg(["mean", "std"]).reindex(MODELS).round(3))


def figure(df):
    per = df.groupby(["model", "subject"]).mean(numeric_only=True).reset_index()
    colors = dict(zip(MODELS, ["#888888", "#444444", "#1f77b4", "#2ca02c", "#d62728", "#9467bd"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for name in MODELS:
        g = per[per.model == name].sort_values("age")
        for ax, c in zip(axes, ["bacc", "recall N3"]):
            ax.scatter(g.age, g[c], s=6, color=colors[name], alpha=0.35, lw=0)
            gb = with_bins(g).groupby("group", observed=True)[[c, "age"]].mean()
            ax.plot(gb.age, gb[c], "-o", ms=4, color=colors[name], label=name)
    axes[0].set(xlabel="age (years)", ylabel="stage balanced acc. (per subject)")
    axes[1].set(xlabel="age (years)", ylabel="N3 recall (per subject)")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f"age_curve{SUFFIX}.pdf", dpi=200)
    plt.close(fig)



# --- Slide figures (from the two CSVs): python age_curve.py figures ----------

COLORS = {"EEGNet end-to-end": "#716b5e", "EEGNet frozen + probe": "#b9b1a0", "LaBraM + probe": "#3b6fa8",
          "CBraMod + probe": "#1f6f50", "REVE + probe": "#a8680f", "Mantis + probe": "#8a4f9e"}
SHORT = {m: m.replace(" + probe", "").replace("EEGNet end-to-end", "EEGNet e2e")
         .replace("EEGNet frozen", "EEGNet frozen + LP") for m in MODELS}


SLIDE_MODELS = [m for m in MODELS if m != "EEGNet frozen + probe"]


def slide_figures():
    dfs = {v: with_bins(pd.read_csv(OUT / f"age_curve{s}.csv")) for v, s in [("raw", ""), ("cmmn", "_cmmn")]}
    # 1. balanced accuracy against age, raw and CMMN
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), sharey=True)
    for ax, (v, d) in zip(axes, dfs.items()):
        g = d.groupby(["model", "group", "split"], observed=True).agg(bacc=("bacc", "mean"), age=("age", "mean"))
        g = g.groupby(["model", "group"], observed=True).agg(m=("bacc", "mean"), s=("bacc", "std"), age=("age", "mean"))
        for name in SLIDE_MODELS:
            r = g.loc[name]
            lw = 2.2 if "EEGNet end" in name or "Mantis" in name or "REVE" in name else 1.3
            ax.errorbar(r.age, r.m, r.s, color=COLORS[name], lw=lw, marker="o", ms=3.5, capsize=2, label=SHORT[name])
        ax.set_title("raw signals" if v == "raw" else "after CMMN (one filter per subject)", fontsize=10, color=E.PRIMARY)
        ax.set_xticks([b[0] + (b[1] - b[0]) / 2 for b in BINS], [f"{b[2]}\n({n})" for b, n in zip(BINS, [20, 21, 19, 16])])
        ax.set_xlabel("age group (subjects)")
        ax.axhline(0.2, color=E.MUTED, ls=":", lw=1)
        ax.grid(axis="y", color=E.RULE, lw=0.4)
    axes[0].set(ylabel="stage balanced acc.", ylim=(0.4, 0.76))
    axes[1].legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "age_curve_compare.pdf")
    plt.close(fig)

    # 2. recall per stage, 85-101 y, against the young test subjects, raw and CMMN
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.1), sharey=True)
    x = np.arange(len(STAGES))
    w = 0.8 / len(SLIDE_MODELS)
    for ax, (v, d) in zip(axes, dfs.items()):
        per = d.groupby(["model", "group", "subject"], observed=True).mean(numeric_only=True)
        per = per.groupby(["model", "group"], observed=True).mean()
        for i, name in enumerate(SLIDE_MODELS):
            young = per.loc[(name, "25-34"), [f"recall {s}" for s in STAGES]].values
            old = per.loc[(name, "85-101"), [f"recall {s}" for s in STAGES]].values
            ax.bar(x + (i - (len(SLIDE_MODELS) - 1) / 2) * w, old, w, color=COLORS[name], label=SHORT[name])
            ax.scatter(x + (i - (len(SLIDE_MODELS) - 1) / 2) * w, young, marker="_", s=30, color=E.INK, lw=1, zorder=3)
        ax.set_xticks(x, STAGES)
        ax.set_title(("raw signals" if v == "raw" else "after CMMN") + ": recall at 85-101 y", fontsize=10, color=E.PRIMARY)
        ax.grid(axis="y", color=E.RULE, lw=0.4)
    axes[0].set(ylabel="recall (bars: 85-101 y,\nticks: 25-34 y)", ylim=(0, 1))
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=7.5, ncol=len(SLIDE_MODELS), loc="lower center")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "age_recall_compare.pdf")
    plt.close(fig)


if __name__ == "__main__":
    slide_figures() if VARIANT == "figures" else main()
