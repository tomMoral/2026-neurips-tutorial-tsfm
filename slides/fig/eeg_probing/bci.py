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
- ``noalign``: the same leave-one-subject-out evaluation of the FM probes, CSP and EEGNet
  on the signals without Euclidean alignment (the recipe of the FM papers).
- ``layers`` (3): the probe on every block, leave one subject out.
- ``efficiency`` (2): leave one subject out; 1..8 training subjects drawn from the 8 others
  (at most 3 draws per size), mean over draws and test subjects.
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
SUBJECTS = list(range(1, 10))  # every evaluation: leave one subject out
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


def noalign():
    """Leave one subject out on the raw signals (no EA): FM probes, CSP + LDA, EEGNet."""
    X, Xea, y, subject, groups, ch = data()
    feats = {}
    for name in cm.FM:
        p = cm.CACHE / f"bci_{name}_noea_final.npy"
        if not p.exists():
            np.save(p, cm.extract(name, X, SFREQ, ch, keep_layers=False)["final"])
        feats[name] = cm.flat(np.load(p))
    rows = []
    for s in range(1, 10):
        tr, te = np.flatnonzero(subject != s), np.flatnonzero(subject == s)
        out = {name: cm.logreg_probe(F[tr], y[tr], subject[tr], F[te], Cs=CS)[0] for name, F in feats.items()}
        out["CSP + LDA"] = cm.csp_lda_fit_predict(X[tr], y[tr], X[te], SFREQ)
        out["EEGNet"] = cm.eegnet_fit_predict(X[tr], y[tr], X[te], SFREQ, 2, steps=3000, min_epochs=30, max_epochs=300)
        for name, pred in out.items():
            rows.append(dict(task="motor imagery", model=name, fold=s, alignment="none",
                             score=balanced_accuracy_score(y[te], pred)))
        print("subject", s, {k: round(balanced_accuracy_score(y[te], v), 3) for k, v in out.items()}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(cm.OUT / "results_bci_noalign.csv", index=False, float_format="%.4f")
    print(df.groupby("model").score.agg(["mean", "std"]).round(3))


def layers():
    X, Xea, y, subject, groups, ch = data()
    rows = []
    for name in cm.FM:
        L = features(name, layers=True)
        for layer in range(L.shape[1]):
            F = cm.flat(np.asarray(L[:, layer], dtype=np.float32))
            for k in SUBJECTS:
                tr, te = np.flatnonzero(subject != k), np.flatnonzero(subject == k)
                pred, C = cm.logreg_probe(F[tr], y[tr], subject[tr], F[te], Cs=CS)
                rows.append(dict(task="motor imagery", model=name, layer=layer, n_layers=L.shape[1] - 1, fold=k,
                                 score=balanced_accuracy_score(y[te], pred), C=C))
            print(name, layer, round(np.mean([r["score"] for r in rows[-9:]]), 3), flush=True)
    pd.DataFrame(rows).to_csv(cm.OUT / "results_layers_bci.csv", index=False, float_format="%.4f")


def efficiency(max_draws=3):
    X, Xea, y, subject, groups, ch = data()
    feats = all_features()
    rng = np.random.default_rng(cm.SEED)
    rows = []
    for k in SUBJECTS:
        pool = [s for s in SUBJECTS if s != k]
        te = np.flatnonzero(subject == k)
        for n in range(1, 9):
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


def control():
    """EEGNet on the 8-30 Hz band only (EA signals): without the slow (ocular) components."""
    from mne.filter import filter_data

    X, Xea, y, subject, groups, ch = data()
    Xb = filter_data(Xea.astype(float), SFREQ, 8, 30, verbose=False).astype(np.float32)
    rows = []
    for s in range(1, 10):
        tr, te = np.flatnonzero(subject != s), np.flatnonzero(subject == s)
        pred = cm.eegnet_fit_predict(Xb[tr], y[tr], Xb[te], SFREQ, 2, steps=3000, min_epochs=30, max_epochs=300)
        rows.append(dict(task="motor imagery", model="EEGNet 8-30 Hz", fold=s, score=balanced_accuracy_score(y[te], pred)))
        print(s, round(rows[-1]["score"], 3), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(cm.OUT / "results_bci_eegnet_band.csv", index=False, float_format="%.4f")
    print(df.score.agg(["mean", "std"]).round(3))


def control_fm():
    """The FM probes on the 8-30 Hz band only (EA signals, then band-pass): how much comes from slow components."""
    from mne.filter import filter_data

    X, Xea, y, subject, groups, ch = data()
    Xb = filter_data(Xea.astype(float), SFREQ, 8, 30, verbose=False).astype(np.float32)
    rows = []
    for name in cm.FM:
        p = cm.CACHE / f"bci_{name}_band830_final.npy"
        if not p.exists():
            np.save(p, cm.extract(name, Xb, SFREQ, ch, keep_layers=False)["final"])
        F = cm.flat(np.load(p))
        for s in range(1, 10):
            tr, te = np.flatnonzero(subject != s), np.flatnonzero(subject == s)
            pred, _ = cm.logreg_probe(F[tr], y[tr], subject[tr], F[te], Cs=CS)
            rows.append(dict(task="motor imagery", model=f"{name} 8-30 Hz", fold=s, score=balanced_accuracy_score(y[te], pred)))
        print(name, round(np.mean([r["score"] for r in rows[-9:]]), 3), flush=True)
    pd.DataFrame(rows).to_csv(cm.OUT / "results_bci_fm_band.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    import mne

    mne.set_log_level("ERROR")
    {"main": main, "noalign": noalign, "layers": layers, "efficiency": efficiency, "control": control, "control_fm": control_fm}[sys.argv[1]]()
