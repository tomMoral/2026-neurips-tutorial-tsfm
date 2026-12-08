"""Few labelled subjects, with and without the classic alignment of each task.

The point: in practice there are few labelled subjects, too few to train EEGNet well; an
unsupervised alignment of the signals is another way to help, for any model.

- BCI IV 2a (left/right, both sessions): leave one subject out; 1, 2, 4 or 8 training
  subjects drawn from the 8 others (3 draws, 1 for 8). Raw signals vs Euclidean alignment
  (per subject and session). FM probes (per-electrode tokens), CSP + LDA, EEGNet.
- Sleep-EDF (night 1, 76 subjects): the 20 test subjects of ``sleep.py efficiency``; 1, 2, 4
  or 8 training subjects drawn from the 56 others (3 draws). Raw signals vs CMMN (each subject
  mapped to the barycentre of the spectra of all 76 subjects: unsupervised, no label used).
  FM probes, EEGNet.

- ``sleep_trainref``: the same sleep draws, with CMMN as in Gnassounou et al. (2023): the
  reference is the barycentre of the *training* subjects of each draw; the training and test
  subjects are mapped to it, and the FM features are extracted again for each draw.

Probes: StandardScaler + logistic regression, C by inner 3-fold CV (``common.logreg_probe``).
EEGNet: at least 3000 gradient steps (``common.eegnet_fit_predict``).

Run from the repository root::

    python slides/fig/eeg_probing/align_efficiency.py [sleep|bci]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).parent))
import common as cm  # noqa: E402

N_TRAIN = [1, 2, 4, 8]
N_DRAWS = 3
EEG_FM = ["LaBraM", "CBraMod", "REVE"]
OUT = cm.OUT / "results_align_efficiency.csv"


def save(rows, task):
    df = pd.DataFrame(rows)
    if OUT.exists():
        old = pd.read_csv(OUT)
        df = pd.concat([old[old.task != task], df])
    df.to_csv(OUT, index=False, float_format="%.4f")


def run_sleep():
    import sleep
    import tsfm_utils as tu

    X, y, subject, age = cm.load_sleep()
    p = cm.CACHE / "sleep_X_cmmn.npy"
    if not p.exists():
        np.save(p, tu.cmmn(X, subject, reference=np.unique(subject)).astype(np.float32))
    Xc = np.load(p, mmap_mode="r")
    feats = {"none": {m: sleep.features(m) for m in EEG_FM}, "aligned": {}}
    for m in EEG_FM:
        q = cm.CACHE / f"sleep_{m}_cmmn_final.npy"
        if not q.exists():
            ch = sleep.CH_LABRAM if m == "LaBraM" else sleep.CH_REVE
            np.save(q, cm.extract(m, np.asarray(Xc), sleep.SFREQ, ch, keep_layers=False, batch_size=256)["final"])
            print("extracted", m, flush=True)
        feats["aligned"][m] = cm.flat(np.load(q))
    signals = {"none": X, "aligned": Xc}

    subjects = np.unique(subject)
    s_age = pd.Series(age).groupby(subject).first().loc[subjects].values
    order = subjects[np.argsort(s_age)]
    test_subj = order[1::4][:19].tolist() + [order[-1]]  # the 20 test subjects of sleep.py efficiency
    pool = np.setdiff1d(subjects, test_subj)
    te = np.flatnonzero(np.isin(subject, test_subj))
    rng = np.random.default_rng(cm.SEED)
    rows = []
    for n in N_TRAIN:
        for draw in range(N_DRAWS):
            tr = np.flatnonzero(np.isin(subject, rng.choice(pool, n, replace=False)))
            for al in ("none", "aligned"):
                out = {m: cm.logreg_probe(F[tr], y[tr], subject[tr], F[te])[0] for m, F in feats[al].items()}
                S = signals[al]
                out["EEGNet"] = cm.eegnet_fit_predict(np.asarray(S[tr]), y[tr], np.asarray(S[te]), sleep.SFREQ, 5,
                                                      steps=3000, max_epochs=200, seed=draw)
                for m, pred in out.items():
                    rows.append(dict(task="sleep staging", model=m, alignment=al, n_subjects=n, draw=draw,
                                     fold=-1, score=balanced_accuracy_score(y[te], pred)))
            print("sleep", n, draw, {(r["model"], r["alignment"]): round(r["score"], 3) for r in rows[-8:]},
                  flush=True)
            save(rows, "sleep staging")


def run_sleep_trainref():
    import sleep
    import tsfm_utils as tu

    X, y, subject, age = cm.load_sleep()
    subjects = np.unique(subject)
    s_age = pd.Series(age).groupby(subject).first().loc[subjects].values
    order = subjects[np.argsort(s_age)]
    test_subj = order[1::4][:19].tolist() + [order[-1]]
    pool = np.setdiff1d(subjects, test_subj)
    rng = np.random.default_rng(cm.SEED)  # the same draws as run_sleep
    rows = []
    for n in N_TRAIN:
        for draw in range(N_DRAWS):
            chosen = rng.choice(pool, n, replace=False)
            idx = np.flatnonzero(np.isin(subject, np.concatenate([chosen, test_subj])))
            Xm = tu.cmmn(X[idx], subject[idx], reference=chosen).astype(np.float32)
            ys, ss = y[idx], subject[idx]
            tr, te = np.flatnonzero(np.isin(ss, chosen)), np.flatnonzero(~np.isin(ss, chosen))
            out = {}
            for m in EEG_FM:
                ch = sleep.CH_LABRAM if m == "LaBraM" else sleep.CH_REVE
                F = cm.flat(cm.extract(m, Xm, sleep.SFREQ, ch, keep_layers=False, batch_size=256)["final"])
                out[m] = cm.logreg_probe(F[tr], ys[tr], ss[tr], F[te])[0]
            out["EEGNet"] = cm.eegnet_fit_predict(Xm[tr], ys[tr], Xm[te], sleep.SFREQ, 5, steps=3000, max_epochs=200,
                                                  seed=draw)
            for m, pred in out.items():
                rows.append(dict(task="sleep staging, CMMN on training subjects", model=m, alignment="aligned",
                                 n_subjects=n, draw=draw, fold=-1, score=balanced_accuracy_score(ys[te], pred)))
            print("sleep trainref", n, draw, {r["model"]: round(r["score"], 3) for r in rows[-4:]}, flush=True)
            save(rows, "sleep staging, CMMN on training subjects")


def run_bci():
    import bci

    X, Xea, y, subject, groups, ch = bci.data()
    feats = {"none": {m: cm.flat(np.load(cm.CACHE / f"bci_{m}_noea_final.npy")) for m in EEG_FM},
             "aligned": {m: bci.features(m) for m in EEG_FM}}
    signals = {"none": X, "aligned": Xea}
    rng = np.random.default_rng(cm.SEED)
    rows = []
    for s in range(1, 10):
        pool = [k for k in range(1, 10) if k != s]
        te = np.flatnonzero(subject == s)
        for n in N_TRAIN:
            for draw in range(1 if n == len(pool) else N_DRAWS):
                chosen = rng.choice(pool, n, replace=False)
                tr = np.flatnonzero(np.isin(subject, chosen))
                g = bci.inner_groups(subject, groups, tr)
                for al in ("none", "aligned"):
                    S = signals[al]
                    out = {m: cm.logreg_probe(F[tr], y[tr], g, F[te], Cs=bci.CS)[0] for m, F in feats[al].items()}
                    out["CSP + LDA"] = cm.csp_lda_fit_predict(S[tr], y[tr], S[te], bci.SFREQ)
                    out["EEGNet"] = cm.eegnet_fit_predict(S[tr], y[tr], S[te], bci.SFREQ, 2, steps=3000,
                                                          min_epochs=30, max_epochs=300, seed=draw)
                    for m, pred in out.items():
                        rows.append(dict(task="motor imagery", model=m, alignment=al, n_subjects=n, draw=draw,
                                         fold=s, score=balanced_accuracy_score(y[te], pred)))
        d = pd.DataFrame(rows)
        print("bci subject", s, d[d.fold == s].groupby(["alignment", "n_subjects", "model"]).score.mean()
              .unstack(0).round(3).to_string(), flush=True)
        save(rows, "motor imagery")


if __name__ == "__main__":
    import mne

    mne.set_log_level("ERROR")
    steps = sys.argv[1:] or ["sleep", "bci"]
    for step in steps:
        {"sleep": run_sleep, "sleep_trainref": run_sleep_trainref, "bci": run_bci}[step]()
