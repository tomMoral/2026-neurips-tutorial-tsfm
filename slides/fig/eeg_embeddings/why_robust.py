"""Why do the probes on FM embeddings lose less from young to old, when the t-SNE shows
age just as clearly in every embedding?

Night 1 of Sleep-EDF, split 0 of age_shift.py (probe trained on 6 young subjects).

1. What the probe sees: the embeddings projected on the 2 first stage discriminant
   axes (LDA fitted on the young training epochs), stage centroids of young test and
   old subjects; the shift measured in within-stage standard deviations there.
2. Where the errors come from: confusion matrices, old minus young.
3. Amplitude: the old signals are smaller. (a) young test epochs multiplied by a gain,
   re-embedded, scored by the probe trained on gain 1; (b) each old recording rescaled
   per channel to the std of the young training set, re-embedded and scored.

Run from the repository root, after embeddings.py and age_shift.py:

    python slides/fig/eeg_embeddings/why_robust.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).parent))
import embeddings as E  # noqa: E402
import age_shift as A  # noqa: E402

tu, OUT, CACHE, SEED = E.tu, E.OUT, E.CACHE, E.SEED
STAGES = list(tu.SLEEP_STAGES)
NAMES = ["EEGNet", "LaBraM", "CBraMod", "REVE", "Mantis"]
GAINS = [0.5, 0.7, 1.0, 1.4, 2.0]


def embed(name, X):
    flat = lambda a: a.reshape(len(a), -1)  # noqa: E731
    X = np.asarray(X, dtype=np.float32)
    if name == "LaBraM":
        return flat(E.labram_tokens(X)["mean"])
    if name == "CBraMod":
        return flat(E.cbramod_tokens(X)["mean"])
    if name == "REVE":
        return flat(E.reve_tokens(X, joint=True)["mean"])
    return E.mantis_features(X, 2)


def train_eegnet(X, y, train):
    from braindecode.models import EEGNet

    E.seed_everything()
    scale = X[train].std()
    model = EEGNet(n_chans=2, n_outputs=len(STAGES), n_times=X.shape[-1], sfreq=E.SFREQ)
    model = tu.train_classifier(model, X[train] / scale, y[train], n_epochs=20, seed=SEED)
    return lambda Xn: tu.predict_classifier(model, np.asarray(Xn, dtype=np.float32) / scale)


def cached(path, fn):
    path = CACHE / path
    if path.exists():
        return np.load(path)
    z = fn()
    np.save(path, z)
    return z


def main():
    X_all, y_all, subject_all, night_all = E.load_data()
    first = night_all == 1
    X, y, subject = X_all[first], y_all[first], subject_all[first]
    del X_all
    young = subject < 20
    iy = np.flatnonzero(young)
    tr, te = next(GroupShuffleSplit(n_splits=A.N_SPLITS, test_size=0.4, random_state=0).split(iy, groups=subject[iy]))
    train = np.zeros(len(y), bool)
    train[iy[tr]] = True
    test = np.zeros(len(y), bool)
    test[iy[te]] = True
    old = ~young

    # amplitude per stage and channel, young vs old
    amp = pd.DataFrame([{"stage": STAGES[k], "group": g, "Fpz std": X[m & (y == k)][:, 0].std(),
                         "Pz std": X[m & (y == k)][:, 1].std()}
                        for k in range(len(STAGES)) for g, m in [("young", young), ("old", old)]])
    print(amp.pivot(index="stage", columns="group").round(1))

    # features of night 1, chosen representations (from the caches of age_shift.py)
    pred_e2e, Z_eeg = A.eegnet_split(X, y, train, "raw_0")
    Zs = {"EEGNet": Z_eeg, **{m: E.variants_cached(m, None, "raw")[A.CHOSEN[m]][first] for m in A.FM}}
    probes = {m: E.probe().fit(Z[train], y[train]) for m, Z in Zs.items()}

    # 1. the probe's view
    rows, views = [], {}
    for m, Z in Zs.items():
        S = probes[m][0].transform(Z)
        lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(S[train], y[train])
        P = lda.transform(S)
        views[m] = P[:, :2]
        # shift in within-stage std, in the full LDA space (what a linear classifier can use)
        for k, s in enumerate(STAGES):
            a, b = P[test & (y == k)], P[old & (y == k)]
            within = np.sqrt(np.mean([P[train & (y == j)].var(0).sum() for j in range(len(STAGES))]))
            rows.append({"model": m, "stage": s, "shift / within-stage std (LDA space)":
                         np.linalg.norm(b.mean(0) - a.mean(0)) / within})
    shift = pd.DataFrame(rows).pivot(index="stage", columns="model").droplevel(0, axis=1)[NAMES].loc[STAGES]
    shift.loc["mean"] = shift.mean()
    print("\nage shift in the stage-discriminant space, in within-stage std\n", shift.round(2))

    # 2. confusions
    preds = {"EEGNet e2e": pred_e2e, **{m: probes[m].predict(Z) for m, Z in Zs.items()}}
    conf = {m: (confusion_matrix(y[test], p[test], normalize="true"), confusion_matrix(y[old], p[old], normalize="true"))
            for m, p in preds.items()}
    recall = pd.DataFrame({m: np.diag(c[1]) - np.diag(c[0]) for m, c in conf.items()}, index=STAGES)
    print("\nper-stage recall, old minus young\n", recall.round(2))
    for m, (cy, co) in conf.items():
        d = pd.DataFrame(co - cy, index=STAGES, columns=STAGES)
        print(f"\n{m}: confusion old - young (rows true, cols predicted)\n", d.round(2))

    # 3. amplitude
    eeg_pred = train_eegnet(X, y, train)
    gain_rows = []
    Xt = np.asarray(X[test])
    for g in GAINS:
        for m in NAMES:
            if m == "EEGNet":
                p = eeg_pred(Xt * g)
            else:
                p = probes[m].predict(cached(f"why_{m}_gain{g}.npy", lambda: embed(m, Xt * g)))
            gain_rows.append({"gain": g, "model": m, "acc": balanced_accuracy_score(y[test], p)})
    gain = pd.DataFrame(gain_rows).pivot(index="gain", columns="model", values="acc")[NAMES]
    print("\nyoung test epochs times a gain (probe trained at gain 1)\n", gain.round(3))

    ref = np.asarray(X[train]).std(axis=(0, 2))
    Xo = np.asarray(X[old]).copy()
    so = subject[old]
    for s in np.unique(so):
        Xo[so == s] *= (ref / Xo[so == s].std(axis=(0, 2)))[None, :, None]
    match = {}
    for m in NAMES:
        before = balanced_accuracy_score(y[old], preds[m][old])
        if m == "EEGNet":
            p = eeg_pred(Xo)
            before = balanced_accuracy_score(y[old], eeg_pred(X[old]))
        else:
            p = probes[m].predict(cached(f"why_{m}_oldmatched.npy", lambda: embed(m, Xo)))
        match[m] = {"young test": balanced_accuracy_score(y[test], preds[m][test]) if m != "EEGNet"
                    else balanced_accuracy_score(y[test], eeg_pred(X[test])),
                    "old": before, "old, gain matched": balanced_accuracy_score(y[old], p)}
    match = pd.DataFrame(match).T
    print("\nold recordings rescaled per channel to the young std\n", match.round(3))

    # 4. synthetic ageing: young test epochs filtered by sqrt(PSD old / PSD young), per channel,
    # the full filter, its gain only (same total power change), its shape only (power kept)
    from scipy.signal import welch
    f, Py = welch(np.asarray(X[train]), fs=E.SFREQ, nperseg=3000, axis=-1)
    _, Po = welch(np.asarray(X[old]), fs=E.SFREQ, nperseg=3000, axis=-1)
    Py, Po = Py.mean(0), Po.mean(0)  # (2, n_freqs)
    H = np.sqrt(Po / Py)
    g = np.sqrt(Po.sum(1) / Py.sum(1))[:, None]
    filters = {"full": H, "gain only": np.broadcast_to(g, H.shape), "shape only": H / g}
    print("\nPSD ratio old/young per band (Fpz, Pz):")
    for lo, hi, b in [(0.5, 2, "slow 0.5-2"), (2, 4, "delta 2-4"), (4, 8, "theta"), (8, 12, "alpha"), (12, 16, "sigma"), (16, 30, "beta")]:
        k = (f >= lo) & (f < hi)
        print(f"  {b:12s}", (Po[:, k].sum(1) / Py[:, k].sum(1)).round(2))
    age_rows = []
    for fname, Hf in filters.items():
        Xa = np.fft.irfft(np.fft.rfft(Xt, axis=-1) * Hf[None], n=Xt.shape[-1], axis=-1).astype(np.float32)
        for m in NAMES:
            p = eeg_pred(Xa) if m == "EEGNet" else probes[m].predict(
                cached(f"why_{m}_aged_{fname.replace(' ', '')}.npy", lambda: embed(m, Xa)))
            r = {"filter": fname, "model": m, "acc": balanced_accuracy_score(y[test], p)}
            r.update({f"recall {s}": v for s, v in zip(STAGES, np.diag(confusion_matrix(y[test], p, normalize="true")))})
            age_rows.append(r)
    aged = pd.DataFrame(age_rows)
    with pd.option_context("display.width", 200):
        print("\nyoung test epochs aged synthetically\n", aged.pivot(index="filter", columns="model", values="acc")[NAMES].round(3))
        print(aged.set_index(["filter", "model"]).round(2))
    aged.to_csv(OUT / "why_synthetic_ageing.csv", index=False, float_format="%.4f")

    # 5. margin consumed: logit of the true stage minus the best other, young test vs old
    marg = {}
    for m, Z in Zs.items():
        L = probes[m].decision_function(Z)
        L = L - L.mean(1, keepdims=True)
        true = L[np.arange(len(y)), y]
        L2 = L.copy()
        L2[np.arange(len(y)), y] = -np.inf
        mg = true - L2.max(1)
        marg[m] = {s: (np.median(mg[test & (y == k)]), np.median(mg[old & (y == k)])) for k, s in enumerate(STAGES)}
    print("\nmedian margin (true logit - best other), young test -> old")
    print(pd.DataFrame({m: {s: f"{a:+.1f} -> {b:+.1f}" for s, (a, b) in d.items()} for m, d in marg.items()}))

    shift.to_csv(OUT / "why_shift_lda.csv", float_format="%.3f")
    recall.to_csv(OUT / "why_recall_delta.csv", float_format="%.3f")
    gain.to_csv(OUT / "why_gain.csv", float_format="%.4f")
    match.to_csv(OUT / "why_gain_matched.csv", float_format="%.4f")
    np.savez(CACHE / "why_views.npz", **views, y=y, test=test, old=old, train=train)
    figure(views, y, test, old, shift)


def figure(views, y, test, old, shift):
    colors = list(E.STAGE_COLORS.values())
    fig, axes = plt.subplots(1, len(NAMES), figsize=(13, 3))
    rng = np.random.default_rng(SEED)
    for ax, m in zip(axes, NAMES):
        P = views[m]
        for mask, mk in [(test, "o"), (old, "^")]:
            idx = rng.choice(np.flatnonzero(mask), 1500, replace=False)
            ax.scatter(*P[idx].T, s=1.5, lw=0, c=[colors[k] for k in y[idx]], alpha=0.25, rasterized=True)
        for k in range(len(STAGES)):
            a, b = P[test & (y == k)].mean(0), P[old & (y == k)].mean(0)
            ax.scatter(*a, marker="o", s=40, color=colors[k], edgecolor="k", lw=0.6, zorder=3)
            ax.scatter(*b, marker="^", s=45, color=colors[k], edgecolor="k", lw=0.6, zorder=3)
            ax.annotate("", b, a, arrowprops=dict(arrowstyle="->", lw=1, color="k"), zorder=4)
        ax.set_title(f"{m}  (shift {shift.loc['mean', m]:.2f} σ)", fontsize=10, color=E.PRIMARY)
        ax.set_xticks([]), ax.set_yticks([])
    handles = [plt.Line2D([], [], ls="", marker="o", color=c, label=s) for s, c in E.STAGE_COLORS.items()]
    handles += [plt.Line2D([], [], ls="", marker="o", mfc="w", mec="k", label="young (held out)"),
                plt.Line2D([], [], ls="", marker="^", mfc="w", mec="k", label="old")]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "why_probe_view.pdf", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
