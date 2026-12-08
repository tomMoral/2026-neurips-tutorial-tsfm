"""Sleep-EDF (Sleep Cassette, night 1, 76 subjects, 25-101 y): sleep staging, age regression,
layer-wise probes and label efficiency.

Data: the 30 s epochs of night 1 of the 76 subjects (Fpz-Cz, Pz-Oz, 100 Hz), from the
caches of eeg_embeddings (``tu.load_sleep_data`` protocol: 30 min of wake kept around the sleep).

Steps (``python slides/fig/eeg_probing/sleep.py STEP``):

- ``extract``: frozen features of every FM, final and every block, cached in .cache/eeg_probing/.
- ``stage`` (1a): 5-fold GroupKFold over the 76 subjects (shuffled, seed 0); linear probes
  (C by inner 3-fold group CV), band power + the same probe, EEGNet from scratch
  (20 epochs, as in the notebook). Balanced accuracy over the test epochs of each fold.
- ``age`` (1d): ridge on the epoch features (alpha by inner 5-fold group CV, scored on
  subject MAE), the prediction of a subject is the mean of its epoch predictions;
  5-fold GroupKFold, 5 repetitions of the folds. Baselines: the mean age of the
  training subjects, band power + ridge.
- ``layers`` (3): the same probes on the output of every block. To keep it cheap, the
  stage probe is trained on 200 random epochs per training subject (tested on all
  epochs), and the age ridge uses 1 repetition of the folds.
- ``efficiency`` (2): 20 fixed test subjects (stratified by age), training on 1, 2, 4,
  8, 16 or all 56 other subjects, 5 random draws (1 for 56).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
import common as cm  # noqa: E402

SFREQ = 100
CH_LABRAM, CH_REVE = ["FPZ", "PZ"], ["Fpz", "Pz"]


def features(name, layers=False):
    fin, lay = cm.CACHE / f"sleep_{name}_final.npy", cm.CACHE / f"sleep_{name}_layers.npy"
    if not fin.exists():
        X, *_ = cm.load_sleep()
        start = time.perf_counter()
        out = cm.extract(name, X, SFREQ, CH_LABRAM if name == "LaBraM" else CH_REVE, batch_size=256)
        np.save(fin, out["final"])
        np.save(lay, out["layers"])
        print(f"{name}: final {out['final'].shape}, layers {out['layers'].shape}, "
              f"{time.perf_counter() - start:.0f} s", flush=True)
    return np.load(lay, mmap_mode="r") if layers else cm.flat(np.load(fin))


def band_power():
    p = cm.CACHE / "sleep_bandpower.npy"
    if not p.exists():
        X, *_ = cm.load_sleep()
        np.save(p, cm.band_power(X, SFREQ).astype(np.float32))
    return np.load(p)


def meta():
    p = cm.CACHE / "sleep_meta.npz"
    if not p.exists():
        _, y, subject, age = cm.load_sleep()
        np.savez(p, y=y, subject=subject, age=age)
    d = np.load(p)
    return d["y"], d["subject"], d["age"]


def outer_folds(subject, seed=0, k=5):
    return list(GroupKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(subject)), groups=subject))


# --- 1a: sleep staging -----------------------------------------------------------------

def stage():
    y, subject, age = meta()
    folds = outer_folds(subject)
    feats = {name: features(name) for name in cm.FM}
    feats["band power"] = band_power()
    rows = []
    for k, (tr, te) in enumerate(folds):
        for name, F in feats.items():
            pred, C = cm.logreg_probe(F[tr], y[tr], subject[tr], F[te])
            rows.append(dict(task="sleep staging", model=name, fold=k, score=balanced_accuracy_score(y[te], pred), C=C))
            print(k, name, round(rows[-1]["score"], 3), "C", C, flush=True)
    X, *_ = cm.load_sleep()
    for k, (tr, te) in enumerate(folds):
        start = time.perf_counter()
        pred = cm.eegnet_fit_predict(X[tr], y[tr], X[te], SFREQ, 5, steps=0, min_epochs=20, max_epochs=20)  # 20 epochs
        rows.append(dict(task="sleep staging", model="EEGNet", fold=k, score=balanced_accuracy_score(y[te], pred)))
        print(k, "EEGNet", round(rows[-1]["score"], 3), f"{time.perf_counter() - start:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(cm.OUT / "results_sleep_staging.csv", index=False, float_format="%.4f")
    print(df.groupby("model").score.agg(["mean", "std"]).round(3))


# --- 1d: age regression -----------------------------------------------------------------

def age_scores(pred_epoch, age, subject, mask):
    df = pd.DataFrame({"p": pred_epoch, "a": age[mask], "s": subject[mask]}).groupby("s").mean()
    return df


def age_regression(feats, n_rep=5, tag="age"):
    y, subject, age = meta()
    rows, preds = [], []
    for rep in range(n_rep):
        oof = {name: np.zeros(len(age)) for name in [*feats, "mean age"]}
        for k, (tr, te) in enumerate(outer_folds(subject, seed=rep)):
            for name, F in feats.items():
                p, alpha = cm.ridge_probe(F[tr], age[tr], subject[tr], F[te], subject[te])
                oof[name][te] = p
            train_subj = pd.Series(age[tr]).groupby(subject[tr]).first()
            oof["mean age"][te] = train_subj.mean()
        for name, p in oof.items():
            d = pd.DataFrame({"p": p, "a": age, "s": subject}).groupby("s").mean()
            rows.append(dict(task="age regression", model=name, rep=rep, MAE=mean_absolute_error(d.a, d.p),
                             R2=r2_score(d.a, d.p), n_subjects=len(d)))
            if rep == 0:
                preds.append(d.assign(model=name).reset_index())
        print(tag, "rep", rep, {r["model"]: round(r["MAE"], 2) for r in rows[-len(oof):]}, flush=True)
    return pd.DataFrame(rows), pd.concat(preds)


def age():
    feats = {name: features(name) for name in cm.FM}
    feats["band power"] = band_power()
    df, preds = age_regression(feats)
    df.to_csv(cm.OUT / "results_age.csv", index=False, float_format="%.4f")
    preds.to_csv(cm.OUT / "results_age_predictions.csv", index=False, float_format="%.3f")
    print(df.groupby("model")[["MAE", "R2"]].agg(["mean", "std"]).round(3))


# --- 3: layer-wise probes ------------------------------------------------------------------

def subject_level_age(F, y, subject, age, seeds=(0,)):
    """One vector per subject (mean epoch features per stage, concatenated), RidgeCV, 5-fold over subjects."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    subjects = np.unique(subject)
    a = pd.Series(age).groupby(subject).first().loc[subjects].values
    Z = np.array([np.concatenate([F[(subject == s) & (y == k)].mean(0) if ((subject == s) & (y == k)).any()
                                  else F[subject == s].mean(0) for k in range(5)]) for s in subjects])
    out = []
    for seed in seeds:
        p = np.zeros(len(a))
        for tr, te in KFold(5, shuffle=True, random_state=seed).split(Z):
            p[te] = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 6, 30))).fit(Z[tr], a[tr]).predict(Z[te])
        out.append((mean_absolute_error(a, p), r2_score(a, p)))
    return np.mean(out, 0)


def subject_level_age(F, y, subject, age, seeds=(0,)):
    """One vector per subject (mean epoch features per stage, concatenated), RidgeCV, 5-fold over subjects."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    subjects = np.unique(subject)
    a = pd.Series(age).groupby(subject).first().loc[subjects].values
    Z = np.array([np.concatenate([F[(subject == s) & (y == k)].mean(0) if ((subject == s) & (y == k)).any()
                                  else F[subject == s].mean(0) for k in range(5)]) for s in subjects])
    out = []
    for seed in seeds:
        p = np.zeros(len(a))
        for tr, te in KFold(5, shuffle=True, random_state=seed).split(Z):
            clf = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 6, 30)))
            p[te] = clf.fit(Z[tr], a[tr]).predict(Z[te])
        out.append((mean_absolute_error(a, p), r2_score(a, p)))
    return np.mean(out, 0)


def layers():
    """Cheap version: stage probe trained on 100 random epochs per training subject (tested on all epochs),
    C in {0.01, 0.1, 1} (L-BFGS, 200 iterations), REVE every other block; age with the subject-level ridge (5-fold x 3 seeds)."""
    y, subject, age = meta()
    rng = np.random.default_rng(cm.SEED)
    sub = np.zeros(len(y), bool)
    for s in np.unique(subject):
        i = np.flatnonzero(subject == s)
        sub[rng.choice(i, min(100, len(i)), replace=False)] = True
    folds = outer_folds(subject)
    rows = []
    for name in cm.FM:
        L = np.load(cm.CACHE / f"sleep_{name}_layers.npy")  # in memory, float16
        step = 2 if name == "REVE" else 1  # REVE: every other block (22 blocks)
        for layer in range(0, L.shape[1], step):
            F = cm.flat(L[:, layer].astype(np.float32))
            for k, (tr, te) in enumerate(folds):
                trs = tr[sub[tr]]
                pred, C = cm.logreg_probe(F[trs], y[trs], subject[trs], F[te], Cs=(1e-2, 1e-1, 1.0), max_iter=200)
                rows.append(dict(task="sleep staging", model=name, layer=layer, n_layers=L.shape[1] - 1, fold=k,
                                 score=balanced_accuracy_score(y[te], pred)))
            mae, r2 = subject_level_age(F, y, subject, age, seeds=(0, 1, 2))
            rows.append(dict(task="age regression", model=name, layer=layer, n_layers=L.shape[1] - 1, fold=-1,
                             score=mae, R2=r2))
            st = np.mean([r["score"] for r in rows[-6:-1]])
            print(f"{name} layer {layer}: stage {st:.3f}, age MAE {mae:.2f} R2 {r2:.2f}", flush=True)
            pd.DataFrame(rows).to_csv(cm.OUT / "results_layers_sleep.csv", index=False, float_format="%.4f")
        del L


# --- 2: label efficiency ---------------------------------------------------------------------

N_TRAIN = [1, 2, 4, 8, 16, 56]
N_DRAWS = 5


def efficiency():
    y, subject, age = meta()
    subjects = np.unique(subject)
    s_age = pd.Series(age).groupby(subject).first().loc[subjects].values
    order = subjects[np.argsort(s_age)]
    test_subj = order[1::4][:19].tolist() + [order[-1]]  # 20 test subjects, every 4th by age
    pool = np.setdiff1d(subjects, test_subj)
    print("test subjects", sorted(test_subj), "pool", len(pool), flush=True)
    te = np.isin(subject, test_subj)
    feats = {name: features(name) for name in cm.FM}
    feats["band power"] = band_power()
    X, *_ = cm.load_sleep()
    rng = np.random.default_rng(cm.SEED)
    rows = []
    for n in N_TRAIN:
        for draw in range(1 if n == len(pool) else N_DRAWS):
            chosen = rng.choice(pool, n, replace=False)
            tr = np.isin(subject, chosen)
            for name, F in feats.items():
                pred, C = cm.logreg_probe(F[tr], y[tr], subject[tr], F[te])
                rows.append(dict(task="sleep staging", model=name, n_subjects=n, draw=draw,
                                 score=balanced_accuracy_score(y[te], pred)))
            # EEGNet: 20 epochs as in the notebook, at least 3000 gradient steps for small sets
            pred = cm.eegnet_fit_predict(X[tr], y[tr], X[te], SFREQ, 5, steps=3000, max_epochs=200, seed=draw)
            rows.append(dict(task="sleep staging", model="EEGNet", n_subjects=n, draw=draw,
                             score=balanced_accuracy_score(y[te], pred)))
            print(n, draw, {r["model"]: round(r["score"], 3) for r in rows[-len(feats) - 1:]}, flush=True)
        pd.DataFrame(rows).to_csv(cm.OUT / "results_efficiency_sleep.csv", index=False, float_format="%.4f")


def age_subject_level(n_rep=5):
    """Variant: one vector per subject (mean of its epoch features, per stage, concatenated), RidgeCV
    (leave-one-subject-out GCV inside the training subjects), 5-fold over subjects x 5 repetitions."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    y, subject, age = meta()
    subjects = np.unique(subject)
    a = pd.Series(age).groupby(subject).first().loc[subjects].values
    feats = {name: features(name) for name in cm.FM}
    feats["band power"] = band_power()
    rows = []
    for name, F in feats.items():
        Z = []
        for s in subjects:
            m = subject == s
            Z.append(np.concatenate([F[m & (y == k)].mean(0) if (m & (y == k)).any() else F[m].mean(0)
                                     for k in range(5)]))
        Z = np.array(Z)
        for rep in range(n_rep):
            p = np.zeros(len(a))
            for tr, te in KFold(5, shuffle=True, random_state=rep).split(Z):
                clf = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 6, 30))).fit(Z[tr], a[tr])
                p[te] = clf.predict(Z[te])
            rows.append(dict(task="age regression (subject-level)", model=name, rep=rep,
                             MAE=mean_absolute_error(a, p), R2=r2_score(a, p)))
    for rep in range(n_rep):
        p = np.zeros(len(a))
        for tr, te in KFold(5, shuffle=True, random_state=rep).split(a):
            p[te] = a[tr].mean()
        rows.append(dict(task="age regression (subject-level)", model="mean age", rep=rep,
                         MAE=mean_absolute_error(a, p), R2=r2_score(a, p)))
    df = pd.DataFrame(rows)
    df.to_csv(cm.OUT / "results_age_subjectlevel.csv", index=False, float_format="%.4f")
    print(df.groupby("model")[["MAE", "R2"]].agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "extract":
        meta(), band_power()
        for name in cm.FM:
            features(name)
    else:
        {"stage": stage, "age": age, "age_subject": age_subject_level, "layers": layers, "efficiency": efficiency}[step]()
