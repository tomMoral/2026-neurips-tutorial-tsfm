"""Does the pretraining corpus of Mantis matter for EEG? Real series against synthetic data.

Three checkpoints of the same family, frozen, with the same read-out as the slides (the "combined"
token of the 3rd transformer layer, each channel on its own, channels concatenated):

- Mantis-8M: MantisV1 pretrained on real time series;
- MantisPlus: the same MantisV1 architecture, pretrained on the synthetic CauKer data;
- Mantis (MantisV2, the one of the slides): a new architecture, also pretrained on CauKer.

Mantis-8M against MantisPlus isolates the corpus; MantisPlus against MantisV2 the architecture.
Same protocols as the slides, without EEGNet: sleep staging (5 folds over subjects), age
(subject-level ridge, 5 x 5 folds), BCI IV 2a (leave one subject out, EA signals), Siena seizures
(unsupervised kNN, 21 recordings). ``layers`` probes every block on sleep and BCI.

    python slides/fig/eeg_probing/mantis_versions.py extract|main|layers
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, r2_score

sys.path.insert(0, str(Path(__file__).parent))
import bci  # noqa: E402
import common as cm  # noqa: E402
import siena  # noqa: E402
import sleep  # noqa: E402

MODELS = ["Mantis-8M", "MantisPlus", "Mantis"]
LABEL = {"Mantis-8M": "Mantis-8M (V1, real)", "MantisPlus": "MantisPlus (V1, synthetic)",
         "Mantis": "MantisV2 (synthetic)"}


def extract():
    for name in MODELS:
        sleep.features(name), bci.features(name), siena.features(name)


def sleep_staging():
    y, subject, _ = sleep.meta()
    rows = []
    for k, (tr, te) in enumerate(sleep.outer_folds(subject)):
        for name in MODELS:
            F = sleep.features(name)
            pred, C = cm.logreg_probe(F[tr], y[tr], subject[tr], F[te])
            rows.append(dict(task="sleep staging", model=name, fold=k, score=balanced_accuracy_score(y[te], pred)))
            print("sleep", k, name, round(rows[-1]["score"], 3), flush=True)
    return rows


def age():
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    y, subject, age_ = sleep.meta()
    subjects = np.unique(subject)
    a = pd.Series(age_).groupby(subject).first().loc[subjects].values
    rows = []
    for name in MODELS:  # same as sleep.age_subject_level
        F = sleep.features(name)
        Z = np.array([np.concatenate([F[(subject == s) & (y == k)].mean(0) if ((subject == s) & (y == k)).any()
                                      else F[subject == s].mean(0) for k in range(5)]) for s in subjects])
        for rep in range(5):
            p = np.zeros(len(a))
            for tr, te in KFold(5, shuffle=True, random_state=rep).split(Z):
                clf = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 6, 30))).fit(Z[tr], a[tr])
                p[te] = clf.predict(Z[te])
            rows.append(dict(task="age regression (MAE)", model=name, fold=rep, score=mean_absolute_error(a, p),
                             R2=r2_score(a, p)))
        print("age", name, round(np.mean([r["score"] for r in rows[-5:]]), 2), flush=True)
    return rows


def motor_imagery():
    X, Xea, y, subject, groups, ch = bci.data()
    rows = []
    for s in range(1, 10):
        tr, te = np.flatnonzero(subject != s), np.flatnonzero(subject == s)
        g = bci.inner_groups(subject, groups, tr)
        for name in MODELS:
            F = bci.features(name)
            pred, _ = cm.logreg_probe(F[tr], y[tr], g, F[te], Cs=bci.CS)
            rows.append(dict(task="motor imagery", model=name, fold=s, score=balanced_accuracy_score(y[te], pred)))
        print("bci", s, {r["model"]: round(r["score"], 3) for r in rows[-len(MODELS):]}, flush=True)
    return rows


def seizures():
    _, ysz, recording, start, _ = siena.load()
    rows = []
    for name in MODELS:
        score = siena.knn_scores(siena.features(name), recording, start)
        for r, a in siena.auroc_per_recording(score, ysz, recording, start).items():
            rows.append(dict(task="seizure detection (AUROC)", model=name, fold=r, score=a))
        print("siena", name, round(np.mean([r["score"] for r in rows if r["model"] == name]), 3), flush=True)
    return rows


def main():
    df = pd.DataFrame(sleep_staging() + age() + motor_imagery() + seizures())
    df.to_csv(cm.OUT / "results_mantis_versions.csv", index=False, float_format="%.4f")
    g = df.groupby(["task", "model"]).score.agg(["mean", "std"]).unstack("model")
    print(g.round(3).to_string())


def layers():
    """Probe of every block (0: input of the first block) on sleep and BCI."""
    rows = []
    y, subject, _ = sleep.meta()
    folds = sleep.outer_folds(subject)
    for name in MODELS:
        L = np.load(cm.CACHE / f"sleep_{name}_layers.npy")
        for b in range(L.shape[1]):
            F = L[:, b].reshape(len(L), -1).astype(np.float32)
            s = [balanced_accuracy_score(y[te], cm.logreg_probe(F[tr], y[tr], subject[tr], F[te])[0])
                 for tr, te in folds]
            rows.append(dict(task="sleep staging", model=name, block=b, score=np.mean(s), std=np.std(s)))
            print("sleep", name, b, round(np.mean(s), 3), flush=True)
        del L
    X, Xea, yb, subj, groups, ch = bci.data()
    for name in MODELS:
        L = np.load(cm.CACHE / f"bci_{name}_layers.npy")
        for b in range(L.shape[1]):
            F = L[:, b].reshape(len(L), -1).astype(np.float32)
            s = []
            for t in range(1, 10):
                tr, te = np.flatnonzero(subj != t), np.flatnonzero(subj == t)
                pred, _ = cm.logreg_probe(F[tr], yb[tr], bci.inner_groups(subj, groups, tr), F[te], Cs=bci.CS)
                s.append(balanced_accuracy_score(yb[te], pred))
            rows.append(dict(task="motor imagery", model=name, block=b, score=np.mean(s), std=np.std(s)))
            print("bci", name, b, round(np.mean(s), 3), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(cm.OUT / "results_mantis_versions_layers.csv", index=False, float_format="%.4f")
    print(df.pivot_table(index=["task", "block"], columns="model", values="score").round(3).to_string())


if __name__ == "__main__":
    {"extract": extract, "main": main, "layers": layers}[sys.argv[1]]()
