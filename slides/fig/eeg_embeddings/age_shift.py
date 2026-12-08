"""Age is visible in every embedding: does it hurt the stage probe?

Night 1 of Sleep-EDF, 10 young (25-34 y) and 10 old (85-101 y) subjects. A stage
classifier is trained on 6 young subjects and tested on the 4 other young subjects
and on the 10 old ones, as in 03-eeg-application.ipynb:

- EEGNet end-to-end (its own classifier), EEGNet frozen features + linear probe,
  and linear probes on the frozen LaBraM, CBraMod, REVE, Mantis embeddings, with
  the representations chosen in embeddings.py;
- on the raw signals and after CMMN;
- on the notebook split (random_state=0) and on 10 random young splits, for a spread.

Then, on the notebook split, how much the age shift matters to each probe:

- age decoding on unseen subjects (all epochs, and N2 only);
- for each stage s, the age shift delta_s = mean(old, s) - mean(young, s), in the
  standardised features of the probe. Its size relative to the gaps between stage
  means, in the full feature space ("visible") and through the probe's weights
  ("seen by the probe": ||W delta_s|| against ||W (mu_s - mu_s')||);
- cosine between the age direction (shrinkage LDA young vs old) and the probe
  weight vectors, against the cosine of a random direction;
- the young probe on old subjects after projecting out the age direction (LDA),
  and the 5 per-stage shifts (an oracle that uses the old labels).

Run from the repository root, after embeddings.py (it reuses its cache):

    python slides/fig/eeg_embeddings/age_shift.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict

sys.path.insert(0, str(Path(__file__).parent))
import embeddings as E  # noqa: E402

tu = E.tu
OUT, CACHE, SEED = E.OUT, E.CACHE, E.SEED
FM = ["LaBraM", "CBraMod", "REVE", "Mantis"]
CHOSEN = {"LaBraM": "per-channel mean", "CBraMod": "per-channel mean",
          "REVE": E.REVE_RECIPE, "Mantis": "layer 3, channels concatenated (helper)"}
ROWS = ["EEGNet end-to-end", "EEGNet frozen + probe", *[f"{m} + probe" for m in FM]]
N_SPLITS = 10


def eegnet_split(X, y, train, tag):
    """EEGNet trained on ``train`` (cached): its predictions and its frozen features."""
    path = CACHE / f"age_eegnet_{tag}.npz"
    if path.exists():
        d = np.load(path)
        return d["pred"], d["Z"]
    import torch
    from braindecode.models import EEGNet

    E.seed_everything()
    scale = X[train].std()
    model = EEGNet(n_chans=2, n_outputs=len(tu.SLEEP_STAGES), n_times=X.shape[-1], sfreq=E.SFREQ)
    model = tu.train_classifier(model, X[train] / scale, y[train], n_epochs=20, seed=SEED)
    feats = []
    hook = model.final_layer.register_forward_hook(lambda m, inp, out: feats.append(inp[0].flatten(1).cpu()))
    pred = tu.predict_classifier(model, X / scale)
    hook.remove()
    Z = torch.cat(feats).numpy()
    np.savez(path, pred=pred, Z=Z)
    return pred, Z


def per_subject(y, pred, subject, mask):
    return {s: balanced_accuracy_score(y[mask & (subject == s)], pred[mask & (subject == s)])
            for s in np.unique(subject[mask])}


def shift_scores(y, pred, subject, young, test_young):
    return {"young test": balanced_accuracy_score(y[test_young], pred[test_young]),
            "old": balanced_accuracy_score(y[~young], pred[~young]),
            "old per subject": per_subject(y, pred, subject, ~young),
            "young per subject": per_subject(y, pred, subject, test_young)}


def probe_analysis(Z, y, subject, young, train):
    """How the age shift looks to the probe trained on ``train`` (young subjects)."""
    p = E.probe().fit(Z[train], y[train])
    scaler, lr = p[0], p[-1]
    S = scaler.transform(Z)
    W = lr.coef_  # (5, d)
    stages = range(len(tu.SLEEP_STAGES))
    mu_young = np.array([S[young & (y == k)].mean(0) for k in stages])
    delta = np.array([S[~young & (y == k)].mean(0) - mu_young[k] for k in stages])
    pairs = [(a, b) for a in stages for b in stages if a < b]
    gap = np.mean([np.linalg.norm(mu_young[a] - mu_young[b]) for a, b in pairs])
    gap_w = np.mean([np.linalg.norm(W @ (mu_young[a] - mu_young[b])) for a, b in pairs])
    r = {"age shift / stage gap, features": np.mean([np.linalg.norm(d) for d in delta]) / gap,
         "age shift / stage gap, probe": np.mean([np.linalg.norm(W @ d) for d in delta]) / gap_w}
    # Age direction: shrinkage LDA young vs old on all epochs (no stage label)
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(S, young)
    a = lda.coef_[0] / np.linalg.norm(lda.coef_[0])
    cos = np.abs(W @ a) / np.linalg.norm(W, axis=1)
    rng = np.random.default_rng(SEED)
    rand = rng.standard_normal((200, S.shape[1]))
    rand /= np.linalg.norm(rand, axis=1, keepdims=True)
    r["|cos| age direction vs stage weights"] = cos.mean()
    r["|cos| random direction"] = (np.abs(rand @ W.T) / np.linalg.norm(W, axis=1)).mean()
    # Remove the age direction, or the 5 per-stage shifts, then retrain the young probe
    for name, basis in [("old, age direction removed", a[:, None]),
                        ("old, per-stage shifts removed (oracle)", np.linalg.qr(delta.T)[0])]:
        S2 = S - (S @ basis) @ basis.T
        p2 = E.probe().fit(S2[train], y[train])
        r[name] = balanced_accuracy_score(y[~young], p2.predict(S2[~young]))
    # Age decoding on unseen subjects
    for name, m in [("age decoding, unseen subjects", np.ones(len(y), bool)), ("age decoding, N2 only", y == E.N2)]:
        pred = cross_val_predict(E.probe(), Z[m], young[m], cv=GroupKFold(5).split(Z[m], young[m], subject[m]), n_jobs=5)
        r[name] = balanced_accuracy_score(young[m], pred)
    return r


def main():
    X_all, y_all, subject_all, night_all = E.load_data()
    first = night_all == 1
    y, subject = y_all[first], subject_all[first]
    young = subject < 20
    signals = {"raw": X_all[first], "cmmn": np.load(CACHE / "X_nights_cmmn.npy", mmap_mode="r")[first]}
    del X_all
    feats = {v: {m: E.variants_cached(m, None, v)[CHOSEN[m]][first] for m in FM} for v in signals}

    iy = np.flatnonzero(young)
    splits = list(GroupShuffleSplit(n_splits=N_SPLITS, test_size=0.4, random_state=0).split(iy, groups=subject[iy]))
    rows, analysis = [], []
    for k, (tr, te) in enumerate(splits):
        train = np.zeros(len(y), bool)
        train[iy[tr]] = True
        test_young = np.zeros(len(y), bool)
        test_young[iy[te]] = True
        for v, X in signals.items():
            pred, Z_eeg = eegnet_split(np.asarray(X), y, train, f"{v}_{k}")
            models = {"EEGNet end-to-end": pred}
            Zs = {"EEGNet frozen + probe": Z_eeg, **{f"{m} + probe": feats[v][m] for m in FM}}
            for name, Z in Zs.items():
                models[name] = E.probe().fit(Z[train], y[train]).predict(Z)
            for name, p in models.items():
                s = shift_scores(y, p, subject, young, test_young)
                rows.append({"split": k, "variant": v, "model": name, "young test": s["young test"], "old": s["old"],
                             "old per-subject std": np.std(list(s["old per subject"].values())),
                             "young per-subject std": np.std(list(s["young per subject"].values()))})
            if k == 0:
                for name, Z in Zs.items():
                    analysis.append({"variant": v, "model": name, **probe_analysis(Z, y, subject, young, train)})
                    print(f"  analysed {name} ({v})", flush=True)
        print(f"split {k}: test subjects {np.unique(subject[test_young])}", flush=True)

    df = pd.DataFrame(rows)
    df["drop"] = df["young test"] - df["old"]
    df.to_csv(OUT / "age_shift_splits.csv", index=False, float_format="%.4f")
    nb = df[df.split == 0].set_index(["variant", "model"])
    agg = df.groupby(["variant", "model"]).agg(
        young_mean=("young test", "mean"), old_mean=("old", "mean"),
        drop_mean=("drop", "mean"), drop_std=("drop", "std"))
    summary = nb[["young test", "old", "drop", "old per-subject std"]].join(agg).loc[
        [(v, m) for v in signals for m in ROWS]]
    summary.to_csv(OUT / "age_shift_summary.csv", float_format="%.4f")
    an = pd.DataFrame(analysis).set_index(["variant", "model"])
    an.to_csv(OUT / "age_shift_analysis.csv", float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary.round(3))
        print(an.round(3).T)
    figure(summary, signals)


def figure(summary, signals):
    """t-SNE by age (from embeddings.py's cache) next to the young -> old stage accuracy."""
    names = ["EEGNet", "LaBraM", "CBraMod", "REVE", "Mantis"]
    tsne = {m: np.load(CACHE / f"tsne2_{m}_raw.npy") for m in names}
    # the points of embeddings.tsne_maps: 120 epochs per recording, same seed
    _, y_all, subject_all, night_all = E.load_data()
    rng = np.random.default_rng(SEED)
    rec = subject_all * 10 + night_all
    idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(rec == r), 120, replace=False) for r in np.unique(rec)]))
    old = subject_all[idx] >= 20
    young_c, old_c = plt.get_cmap("winter")(0.35), plt.get_cmap("autumn")(0.2)

    fig = plt.figure(figsize=(11, 4.4))
    gs = fig.add_gridspec(2, 5, height_ratios=[1, 1.15], hspace=0.35, wspace=0.05)
    for j, m in enumerate(names):
        ax = fig.add_subplot(gs[0, j])
        order = np.random.default_rng(SEED).permutation(len(idx))
        ax.scatter(*tsne[m][order].T, s=1, lw=0, rasterized=True, c=[old_c if o else young_c for o in old[order]])
        ax.set_title(m, fontsize=10, color=E.PRIMARY)
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    ax = fig.add_subplot(gs[1, :])
    raw = summary.loc["raw"]
    x = np.arange(len(ROWS))
    ax.bar(x - 0.2, raw["young test"], 0.4, color=young_c, label="young, held-out subjects")
    ax.bar(x + 0.2, raw["old"], 0.4, color=old_c, label="old subjects")
    for i, (_, r) in enumerate(raw.iterrows()):
        ax.annotate(f"$-${r['drop']:.2f}\n(±{r['drop_std']:.2f})", (i + 0.2, r["old"]), ha="center", va="bottom",
                    fontsize=7.5, color=E.INK, xytext=(0, 2), textcoords="offset points")
    ax.axhline(0.2, color=E.MUTED, ls=":", lw=1)
    ax.set(ylim=(0, 0.95), ylabel="stage balanced acc.")
    ax.set_xticks(x, [r.replace(" + probe", "\n+ probe").replace(" end-to-end", "\nend-to-end").replace(" frozen", "\nfrozen")
                      for r in ROWS], fontsize=8)
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
    handles = [plt.Line2D([], [], ls="", marker="o", ms=4, color=young_c, label="25-34 years"),
               plt.Line2D([], [], ls="", marker="o", ms=4, color=old_c, label="85-101 years")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.53))
    fig.savefig(OUT / "age_shift.pdf", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
