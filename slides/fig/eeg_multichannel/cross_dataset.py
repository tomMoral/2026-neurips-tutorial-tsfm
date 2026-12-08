"""Single-channel ablation on a second dataset, and transfer across datasets with few electrodes in common.

Datasets, left vs right hand motor imagery, 4 s cue-locked windows at 200 Hz:

- BCI IV 2a (BNCI 2014-001): 9 subjects x 2 sessions, 22 central electrodes,
  the 4 s after the cue (2-6 s of the trial).
- PhysioNet EEG Motor Movement/Imagery (``mne.datasets.eegbci``): imagery runs
  4, 8, 12 (T1 left fist, T2 right fist), 0-4 s after the cue, 160 -> 200 Hz,
  64 electrodes (10-10). Subjects 88, 92, 100 and 104 are left out (other
  sampling rates or run lengths): 105 subjects.

Common processing, as in ``missing_channels.py``: Euclidean alignment (EA) per
subject (and session), LaBraM and CBraMod in units of 100 uV (after EA, a fixed
scale of 10 uV for both datasets), REVE z-scored over channels and time
together and clipped at 15. FM features: tokens of each electrode averaged over
time, one slot per electrode, StandardScaler + logistic regression (C = 0.1).
Log-variance in 8-30 Hz per channel. Riemann: common average, 8-30 Hz,
Ledoit-Wolf covariances, re-centered per subject, tangent space, logistic regression.

Step A (``--step A``): single channel against multichannel on PhysioNet (64
electrodes), cross-subject, 5-fold GroupKFold over subjects (shuffled, seed 0),
with and without EA. Then a PCA check (fit inside the folds, 64 and 256
components, 3 seeds of the subject folds) on both datasets.

Step B (``--step B``): train on one dataset, test on the other. PhysioNet is
restricted to the 19 electrodes of the 10-20 system, which share only Fz, C3,
Cz, C4 and Pz with BCI IV 2a. Three ways to bridge the montages:

1. FMs native: each dataset with its own montage. Read-outs: the slots of the 5
   common electrodes; the tokens pooled over all electrodes; an attentive
   read-out (learned queries over the present electrodes, union of the montages).
2. Common electrodes only: every model is given the 5 shared electrodes.
3. Field interpolation (Mellot et al.) of PhysioNet to the 22 electrodes of BCI
   IV 2a (fsaverage sources, minimum norm, regularisation 1e-3), then Riemann
   re-centered per subject, and the FMs, Mantis and log-variance on that montage.

Results go to ``results_singlechannel_physionet.csv``, ``results_pca.csv`` and
``results_cross_dataset.csv``; features are cached in ``.cache/eeg_multichannel/``.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import missing_channels as mc  # noqa: E402
import probe_tests as pt  # noqa: E402
import tsfm_utils as tu  # noqa: E402

CACHE = Path(".cache/eeg_multichannel/cross")
PN_RUNS = [4, 8, 12]
PN_BAD = (88, 92, 100, 104)
PN19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
        "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
COMMON = ["Fz", "C3", "Cz", "C4", "Pz"]
EA_SCALE = 10.0  # uV, LaBraM and CBraMod inputs after EA, both datasets
FOUNDATION = mc.FOUNDATION


# --- Data -------------------------------------------------------------------

def load_physionet():
    """``X`` (n, 64, 800) in uV at 200 Hz, ``y`` (0 left, 1 right), subject, channel names."""
    path = CACHE / "physionet.npz"
    if path.exists():
        d = np.load(path, allow_pickle=True)
        return d["X"], d["y"], d["subject"], list(d["ch_names"])
    import mne
    from mne.datasets import eegbci
    from scipy.signal import resample_poly

    mne.set_log_level("ERROR")
    X, y, subject = [], [], []
    for s in range(1, 110):
        if s in PN_BAD:
            continue
        for f in eegbci.load_data(s, PN_RUNS, update_path=False):
            raw = mne.io.read_raw_edf(f, preload=True)
            eegbci.standardize(raw)
            raw.set_montage("standard_1005")
            events, _ = mne.events_from_annotations(raw, event_id={"T1": 0, "T2": 1})
            ep = mne.Epochs(raw, events, {"T1": 0, "T2": 1}, tmin=0, tmax=4 - 1 / raw.info["sfreq"],
                            baseline=None, preload=True)
            X.append(resample_poly(ep.get_data(units="uV"), 5, 4, axis=-1).astype(np.float32))
            y.append(ep.events[:, 2])
            subject.append(np.full(len(ep), s))
            ch_names = raw.ch_names
    X, y, subject = np.concatenate(X), np.concatenate(y), np.concatenate(subject)
    np.savez(path, X=X, y=y, subject=subject, ch_names=np.array(ch_names))
    return X, y, subject, ch_names


def load_bci():
    X, y, subject, session = mc.load()
    return X, y, subject, subject * 10 + session, list(mc.CH)


# --- Features -----------------------------------------------------------------

def ea(X, groups, reg=1e-6):
    out = np.empty_like(X)
    for g in np.unique(groups):
        m = groups == g
        R = np.einsum("nct,ndt->cd", X[m], X[m]) / (m.sum() * X.shape[-1])
        R = R + reg * np.trace(R) / len(R) * np.eye(len(R))
        out[m] = np.einsum("cd,ndt->nct", mc._fn(R, lambda w: w ** -.5), X[m])
    return out.astype(np.float32)


def car(X):
    return X - X.mean(1, keepdims=True)


def riemann(X, groups):
    from mne.filter import filter_data
    from sklearn.covariance import ledoit_wolf

    Xb = filter_data(car(X).astype(float), mc.SFREQ, 8, 30, verbose=False)
    C = np.stack([ledoit_wolf(x.T)[0] for x in Xb])
    for g in np.unique(groups):
        m = groups == g
        isq = mc._fn(mc.riemann_mean(C[m]), lambda w: w ** -.5)
        C[m] = isq @ C[m] @ isq
    L = mc._fn(C, np.log)
    iu = np.triu_indices(X.shape[1])
    return L[:, iu[0], iu[1]] * np.where(iu[0] == iu[1], 1, np.sqrt(2))


def log_var(X):
    from mne.filter import filter_data

    return np.log(filter_data(X.astype(float), mc.SFREQ, 8, 30, verbose=False).var(-1) + 1e-6)


def cached(key, fn, dtype=np.float16):
    path = CACHE / f"{key}.npy"
    if path.exists():
        return np.load(path).astype(np.float32)
    out = fn()
    np.save(path, out.astype(dtype))
    return out.astype(np.float32)


_FM = None


def fm():
    global _FM
    if _FM is None:
        _FM = pt.FM(800)
    return _FM


def tokens(name, X, names, aligned, raw_scale=None):
    """(n, c, D): the tokens of each electrode averaged over time, one forward pass."""
    P = fm().prepare(name, X, EA_SCALE if aligned else 1.0)
    return fm().tokens(name, P, names=names)


def single_tokens(name, X, names, aligned):
    P = fm().prepare(name, X, EA_SCALE if aligned else 1.0)  # scaling on the whole window
    return np.concatenate([fm().tokens(name, P[:, [i]], names=[c]) for i, c in enumerate(names)], axis=1)


def probe(n_components=None, seed=0):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    steps = [StandardScaler()]
    if n_components:
        steps += [PCA(n_components, random_state=seed), StandardScaler()]
    return make_pipeline(*steps, LogisticRegression(C=0.1, max_iter=3000))


def group_folds(subject, n_splits, seed):
    from sklearn.model_selection import GroupKFold

    cv = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(np.isin(np.arange(len(subject)), tr), np.isin(np.arange(len(subject)), te))
            for tr, te in cv.split(subject, groups=subject)]


# --- Step A -------------------------------------------------------------------

def step_a():
    from sklearn.metrics import balanced_accuracy_score as bacc

    X, y, subject, names = load_physionet()
    print("PhysioNet", X.shape, np.bincount(y), len(np.unique(subject)), "subjects", flush=True)
    inputs = {"EA": ea(X, subject), "no EA": X}
    feats = {}
    for prep, Xp in inputs.items():
        tag = prep.replace(" ", "")
        for name in FOUNDATION:
            feats[name, "multichannel", prep] = cached(f"pn_{name}_{tag}_multi", lambda: tokens(
                name, Xp, names, prep == "EA")).reshape(len(X), -1)
            feats[name, "single-channel", prep] = cached(f"pn_{name}_{tag}_single", lambda: single_tokens(
                name, Xp, names, prep == "EA")).reshape(len(X), -1)
            print(name, prep, "done", flush=True)
        feats["Mantis", "single-channel", prep] = cached(f"pn_Mantis_{tag}", lambda: tu.mantis_embed(Xp))
        feats["log-variance", "single-channel", prep] = log_var(Xp)
    feats["Riemann", "multichannel", "re-centering"] = riemann(X, subject)
    folds = group_folds(subject, 5, 0)
    rows = []
    for (model, mode, prep), F in feats.items():
        for k, (tr, te) in enumerate(folds):
            pred = probe().fit(F[tr], y[tr]).predict(F[te])
            rows.append(dict(model=model, mode=mode, alignment=prep, fold=k, accuracy=bacc(y[te], pred),
                             n_features=F.shape[1]))
        print(model, mode, prep, np.mean([r["accuracy"] for r in rows[-5:]]).round(3), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(mc.OUT / "results_singlechannel_physionet.csv", index=False)
    print(df.pivot_table(index=["model", "mode"], columns="alignment", values="accuracy").round(3).to_string(),
          flush=True)

    # PCA check: Mantis + EA against the EEG FMs, both datasets, 3 seeds of folds
    Xb, yb, sb, gb, chb = load_bci()
    bci = {"Mantis": np.load(".cache/eeg_multichannel/tests/Mantis_EA.npy"),
           **{n: np.load(f".cache/eeg_multichannel/tests/{n}_EA_multi.npy").reshape(len(Xb), -1)
              for n in FOUNDATION}}
    pn = {"Mantis": feats["Mantis", "single-channel", "EA"],
          **{n: feats[n, "multichannel", "EA"] for n in FOUNDATION}}
    rows = []
    for seed in range(3):
        splits = {"PhysioNet, cross (5 folds)": (pn, y, group_folds(subject, 5, seed))}
        bci_folds = group_folds(sb, 3, seed)
        splits["BCI IV 2a, cross (3 folds)"] = (bci, yb, bci_folds)
        if seed == 0:
            within = [((sb == s) & (gb % 10 == 0), (sb == s) & (gb % 10 == 1)) for s in range(1, 10)]
            splits["BCI IV 2a, within (T->E)"] = (bci, yb, within)
        for setting, (F_all, yy, folds) in splits.items():
            for model, F in F_all.items():
                for nc in (None, 64, 256):
                    acc = []
                    for tr, te in folds:
                        k = min(nc, tr.sum() - 1) if nc else None
                        acc.append(bacc(yy[te], probe(k, seed).fit(F[tr], yy[tr]).predict(F[te])))
                    rows.append(dict(setting=setting, model=model, pca=nc or "none", seed=seed,
                                     accuracy=np.mean(acc), n_features=F.shape[1]))
        print("PCA seed", seed, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(mc.OUT / "results_pca.csv", index=False)
    print(df.groupby(["setting", "model", "pca"]).accuracy.agg(["mean", "std"]).round(3).to_string(), flush=True)


# --- Step B -------------------------------------------------------------------

_LF = {}


def leadfield(names):
    key = "_".join(names)
    if key not in _LF:
        import hashlib

        path = CACHE / f"leadfield_{hashlib.md5(key.encode()).hexdigest()[:8]}.npy"
        if not path.exists():
            import os

            import mne

            subjects = mne.datasets.fetch_fsaverage(verbose=False)
            info = mne.create_info(names, mc.SFREQ, "eeg")
            info.set_montage("standard_1005")
            fwd = mne.make_forward_solution(
                info, trans="fsaverage", src=os.path.join(subjects, "bem", "fsaverage-ico-5-src.fif"),
                bem=os.path.join(subjects, "bem", "fsaverage-5120-5120-5120-bem-sol.fif"), eeg=True, meg=False)
            fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True)
            np.save(path, fwd["sol"]["data"])
        _LF[key] = np.load(path)
    return _LF[key]


def field_interpolate(X, src, tgt, reg=1e-3):
    """Potentials at the electrodes ``tgt`` from those at ``src`` (minimum norm on fsaverage), common average."""
    union = list(dict.fromkeys(src + tgt))
    G = leadfield(union)
    Gs = G[[union.index(c) for c in src]]
    Gt = G[[union.index(c) for c in tgt]]
    ref = Gs.mean(0)
    Gs, Gt = Gs - ref, Gt - ref
    K = Gs @ Gs.T
    W = Gt @ Gs.T @ np.linalg.inv(K + reg * np.trace(K) / len(src) * np.eye(len(src)))
    out = np.einsum("ts,nsu->ntu", W, car(X))
    for i, c in enumerate(tgt):  # keep the recorded electrodes
        if c in src:
            out[:, i] = car(X)[:, src.index(c)]
    return car(out).astype(np.float32)


def step_b():
    from sklearn.metrics import balanced_accuracy_score as bacc

    Xp, yp, sp, pn_names = load_physionet()
    idx19 = [pn_names.index(c) for c in PN19]
    data = {}
    Xb, yb, sb, gb, chb = load_bci()
    data["BCI IV 2a"] = dict(X=Xb, y=yb, groups=gb, subject=sb, names=chb)
    data["PhysioNet"] = dict(X=Xp[:, idx19], y=yp, groups=sp, subject=sp, names=PN19)
    union = list(dict.fromkeys(chb + PN19))

    feats = {d: {} for d in data}  # dataset -> method -> features
    attentive = {d: {} for d in data}  # dataset -> model -> (n, union, D) with NaN
    for d, D in data.items():
        tag = "bci" if d == "BCI IV 2a" else "pn19"
        X, groups, names = D["X"], D["groups"], D["names"]
        Xea = ea(X, groups)
        ci = [names.index(c) for c in COMMON]
        Xc = ea(X[:, ci], groups)  # EA on the 5 common electrodes
        Xi = X if d == "BCI IV 2a" else field_interpolate(X, names, chb)  # to the 22 electrodes of 2a
        Xi = car(Xi) if d == "BCI IV 2a" else Xi
        Xiea = ea(Xi, groups, reg=1e-3)
        for name in FOUNDATION:
            T = cached(f"{tag}_{name}_native", lambda: tokens(name, Xea, names, True))
            feats[d][f"1. native, {name}, common slots"] = T[:, ci].reshape(len(X), -1)
            feats[d][f"1. native, {name}, pooled"] = T.mean(1)
            U = np.full((len(X), len(union), T.shape[-1]), np.nan, dtype=np.float32)
            U[:, [union.index(c) for c in names]] = T
            attentive[d][name] = U
            feats[d][f"2. common 5, {name}"] = cached(f"{tag}_{name}_common5", lambda: tokens(
                name, Xc, COMMON, True)).reshape(len(X), -1)
            feats[d][f"3. field interp., {name}"] = cached(f"{tag}_{name}_interp22", lambda: tokens(
                name, Xiea, chb, True)).reshape(len(X), -1)
            print(d, name, "done", flush=True)
        feats[d]["2. common 5, Mantis + EA"] = cached(f"{tag}_Mantis_common5", lambda: tu.mantis_embed(Xc))
        feats[d]["3. field interp., Mantis + EA"] = cached(f"{tag}_Mantis_interp22", lambda: tu.mantis_embed(Xiea))
        feats[d]["2. common 5, log-variance + EA"] = log_var(Xc)
        feats[d]["3. field interp., log-variance + EA"] = log_var(Xiea)
        feats[d]["2. common 5, Riemann"] = riemann(X[:, ci], groups)
        feats[d]["3. field interp., Riemann (Mellot et al.)"] = riemann(Xi, groups)

    rows = []
    for src, tgt in [("BCI IV 2a", "PhysioNet"), ("PhysioNet", "BCI IV 2a")]:
        ys, yt = data[src]["y"], data[tgt]["y"]
        for method in feats[src]:
            pred = probe().fit(feats[src][method], ys).predict(feats[tgt][method])
            rows.append(dict(train=src, test=tgt, method=method, accuracy=bacc(yt, pred)))
        for name in FOUNDATION:
            predict = mc.fit_attentive(attentive[src][name], ys, n_steps=3000)
            rows.append(dict(train=src, test=tgt, method=f"1. native, {name}, attentive",
                             accuracy=bacc(yt, predict(attentive[tgt][name]))))
        print(src, "->", tgt, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(mc.OUT / "results_cross_dataset.csv", index=False)
    print(df.pivot_table(index="method", columns=["train", "test"], values="accuracy").round(3).to_string())


if __name__ == "__main__":
    import mne

    mne.set_log_level("ERROR")
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["A", "B"], required=True)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    step_a() if args.step == "A" else step_b()
