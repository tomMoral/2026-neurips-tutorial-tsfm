"""BCI IV 2a (BNCI 2014-001), left vs right hand motor imagery, cross-subject.

9 subjects x 2 sessions x 144 trials, the 4 s after the cue at 200 Hz, 22 electrodes (no EOG).
Every signal is aligned per subject and session with Euclidean alignment (EA, unsupervised,
also on the test subject), then rescaled to the overall std of the raw signals (uV-like units
for LaBraM and CBraMod). FM features: tokens of each electrode averaged over time, 22 slots
flattened; StandardScaler + logistic regression, C in {1e-4..1} by inner 3-fold CV over the
training subjects.

Baselines: CSP (6 filters, 8-30 Hz) + LDA on the EA signals; Riemann tangent space
(common average, 8-30 Hz, Ledoit-Wolf, re-centred per subject and session) + the same
logistic probe; EEGNet from scratch on the EA signals (at least 3000 gradient steps).

Steps (``python slides/fig/eeg_probing/bci.py STEP``):

- ``main`` (1b): leave-one-subject-out (train on 8 subjects, both sessions), balanced
  accuracy per test subject.
- ``layers`` (3): the probe on every block, 3 folds of 3 test subjects ([1,4,7], [2,5,8], [3,6,9]).
- ``efficiency`` (2): the same 3 folds; 1..6 training subjects drawn from the 6 others
  (at most 5 draws per size), mean over draws and folds.
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).parent))
import common as cm  # noqa: E402

SFREQ = 200
FOLDS = [[1, 4, 7], [2, 5, 8], [3, 6, 9]]
CS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
_DATA = None


def data():
    global _DATA
    if _DATA is None:
        _DATA = cm.load_bci()
    return _DATA


def features(name, layers=False):
    fin, lay = cm.CACHE / f"bci_{name}_final.npy", cm.CACHE / f"bci_{name}_layers.npy"
    if not fin.exists():
        X, Xea, y, subject, groups, ch = data()
        out = cm.extract(name, Xea, SFREQ, ch, batch_size=64)
        np.save(fin, out["final"])
        np.save(lay, out["layers"])
        print(name, out["final"].shape, out["layers"].shape, flush=True)
    return np.load(lay, mmap_mode="r") if layers else cm.flat(np.load(fin))


def riemann():
    p = cm.CACHE / "bci_riemann.npy"
    if not p.exists():
        import missing_channels as mc

        X, Xea, y, subject, groups, ch = data()
        np.save(p, mc.riemann_features(X, groups).astype(np.float32))
    return np.load(p)


def inner_groups(subject, groups, tr):
    return subject[tr] if len(np.unique(subject[tr])) >= 2 else groups[tr]


def evaluate(tr, te, feats, with_eegnet=True, seed=0):
    """{model: prediction on te}."""
    X, Xea, y, subject, groups, ch = data()
    g = inner_groups(subject, groups, tr)
    out = {}
    for name, F in feats.items():
        out[name], _ = cm.logreg_probe(F[tr], y[tr], g, F[te], Cs=CS)
    out["CSP + LDA"] = cm.csp_lda_fit_predict(Xea[tr], y[tr], Xea[te], SFREQ)
    if with_eegnet:
        out["EEGNet"] = cm.eegnet_fit_predict(Xea[tr], y[tr], Xea[te], SFREQ, 2, steps=3000, min_epochs=30,
                                              max_epochs=300, seed=seed)
    return out


def all_features():
    feats = {name: features(name) for name in cm.FM}
    feats["Riemann"] = riemann()
    return feats


def main():
    X, Xea, y, subject, groups, ch = data()
    feats = all_features()
    rows = []
    for s in range(1, 10):
        tr, te = np.flatnonzero(subject != s), np.flatnonzero(subject == s)
        for name, pred in evaluate(tr, te, feats).items():
            rows.append(dict(task="motor imagery", model=name, fold=s, score=balanced_accuracy_score(y[te], pred)))
        print("subject", s, {r["model"]: round(r["score"], 3) for r in rows[-len(feats) - 2:]}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(cm.OUT / "results_bci.csv", index=False, float_format="%.4f")
    print(df.groupby("model").score.agg(["mean", "std"]).round(3))


def layers():
    X, Xea, y, subject, groups, ch = data()
    rows = []
    for name in cm.FM:
        L = features(name, layers=True)
        for layer in range(L.shape[1]):
            F = cm.flat(np.asarray(L[:, layer], dtype=np.float32))
            for k, f in enumerate(FOLDS):
                tr, te = np.flatnonzero(~np.isin(subject, f)), np.flatnonzero(np.isin(subject, f))
                pred, C = cm.logreg_probe(F[tr], y[tr], subject[tr], F[te], Cs=CS)
                rows.append(dict(task="motor imagery", model=name, layer=layer, n_layers=L.shape[1] - 1, fold=k,
                                 score=balanced_accuracy_score(y[te], pred), C=C))
            print(name, layer, round(np.mean([r["score"] for r in rows[-3:]]), 3), flush=True)
    pd.DataFrame(rows).to_csv(cm.OUT / "results_layers_bci.csv", index=False, float_format="%.4f")


def efficiency(max_draws=5):
    X, Xea, y, subject, groups, ch = data()
    feats = all_features()
    rng = np.random.default_rng(cm.SEED)
    rows = []
    for k, f in enumerate(FOLDS):
        pool = [s for s in range(1, 10) if s not in f]
        te = np.flatnonzero(np.isin(subject, f))
        for n in range(1, 7):
            combos = list(combinations(pool, n))
            pick = rng.choice(len(combos), min(max_draws, len(combos)), replace=False)
            for draw, c in enumerate(pick):
                tr = np.flatnonzero(np.isin(subject, combos[c]))
                for name, pred in evaluate(tr, te, feats, seed=draw).items():
                    rows.append(dict(task="motor imagery", model=name, fold=k, n_subjects=n, draw=draw,
                                     train=" ".join(map(str, combos[c])), score=balanced_accuracy_score(y[te], pred)))
            d = pd.DataFrame(rows)
            print(k, n, d[(d.fold == k) & (d.n_subjects == n)].groupby("model").score.mean().round(3).to_dict(),
                  flush=True)
        pd.DataFrame(rows).to_csv(cm.OUT / "results_efficiency_bci.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    import mne

    mne.set_log_level("ERROR")
    {"main": main, "layers": layers, "efficiency": efficiency}[sys.argv[1]]()
