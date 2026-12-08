"""Seizure detection on Siena Scalp EEG (PhysioNet, CC BY 4.0), as anomaly detection on frozen features.

Data: the recordings in ~/mne_data/siena-scalp-eeg (PN00-1..5 of the notebook, plus one to
three recordings of other patients, downloaded with ``curl`` from PhysioNet). Seizure times
from the ``Seizures-list-PNxx.txt`` files (clock times minus the start of the EDF;
recordings with a seizure in the first ``REF_MIN`` minutes are dropped). The 19 electrodes
of the 10-20 system, 512 -> 200 Hz, windows of 10 s, label 1 when the centre of the window
is in a seizure.

Unsupervised (main): per recording, the first ``REF_MIN`` minutes are the reference
(normal EEG, no label used). Each later window is scored by its mean distance to its
``K`` nearest reference windows, in the feature space standardised on the reference.
AUROC per recording (later windows only), averaged over recordings.
Baselines without a model: the std of the window, its line length (mean over the
electrodes); band power with the same kNN detector.

Supervised (secondary): logistic probe across patients (leave one patient out, C by inner
CV over the training patients), AUROC per recording of the test patient.
"""
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
import common as cm  # noqa: E402

FOLDER = Path.home() / "mne_data" / "siena-scalp-eeg"
SFREQ = 200
WIN = 10
REF_MIN = 10
K = 5
CH = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz", "C4", "T4", "T5", "P3", "Pz", "P4", "T6",
      "O1", "O2"]
MODERN = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}  # names known by LaBraM and REVE
CH_MODERN = [MODERN.get(c, c) for c in CH]
CLOCK = re.compile(r"(\d{1,2})\s*[.:]\s*(\d{2})\s*[.:]\s*(\d{2})")


def seizures():
    """{recording: [(start clock, end clock), ...]} from the seizure lists."""
    out = {}
    for f in sorted(FOLDER.glob("sz_PN*.txt")):
        name = None
        for line in f.read_text(errors="ignore").replace("\r", "").splitlines():
            low = line.lower()
            if "file name" in low:
                name = line.split(":", 1)[1].strip().replace("PNO", "PN0").removesuffix(".edf").strip()
                name = re.sub(r"-$", "-1", name)  # "PN11-.edf"
                name = name + "-1" if re.fullmatch(r"PN\d\d", name) else name  # "PN01.edf"
            elif "start time" in low and "registration" not in low:
                start = CLOCK.search(line.split(":", 1)[1])
            elif "end time" in low and "registration" not in low:
                end = CLOCK.search(line.split(":", 1)[1])
                out.setdefault(name, []).append((start.groups(), end.groups()))
    return out


def seconds_from(meas_date, clock):
    t0 = meas_date.replace(tzinfo=None)
    h, m, s = map(int, clock)
    t = t0.replace(hour=h, minute=m, second=s)
    while t < t0 - timedelta(minutes=5):
        t += timedelta(days=1)
    return (t - t0).total_seconds()


def load_recording(name, events):
    import mne

    raw = mne.io.read_raw_edf(FOLDER / f"{name}.edf", preload=False, verbose="ERROR")
    lookup = {c.upper().removeprefix("EEG ").strip(): c for c in raw.ch_names}
    picks = [lookup[c.upper()] for c in CH]
    data = raw.get_data(picks=picks, units="uV")
    data = resample_poly(data, 25, 64, axis=-1).astype(np.float32)  # 512 -> 200 Hz
    size = WIN * SFREQ
    n = data.shape[1] // size
    X = data[:, :n * size].reshape(len(CH), n, size).transpose(1, 0, 2)
    starts = np.arange(n) * WIN
    centre = starts + WIN / 2
    y = np.zeros(n, int)
    times = []
    for a, b in events:
        on, off = seconds_from(raw.info["meas_date"], a), seconds_from(raw.info["meas_date"], b)
        if off < on or off - on > 600:  # a typo in the list (PN00-3: 19.29.29 for 18.29.29, as in tsfm_utils)
            off = on + 60
        times.append((on, off))
        y[(centre >= on) & (centre < off)] = 1
    return X, y, starts, times, raw.times[-1]


def load():
    p = cm.CACHE / "siena.npz"
    if p.exists():
        d = np.load(p, allow_pickle=True)
        return d["X"], d["y"], d["recording"], d["start"], pd.DataFrame(d["info"].tolist())
    sz = seizures()
    Xs, ys, recs, starts, info = [], [], [], [], []
    for f in sorted(FOLDER.glob("PN*.edf")):
        name = f.stem
        if name not in sz:
            print("no seizure list entry for", name)
            continue
        X, y, start, times, dur = load_recording(name, sz[name])
        first = min(t[0] for t in times)
        keep = first > REF_MIN * 60 + 60 and y.sum() > 0
        info.append(dict(recording=name, patient=name.split("-")[0], minutes=dur / 60, n_seizures=len(times),
                         seizure_s=[(round(a), round(b)) for a, b in times], n_windows=len(y),
                         n_seizure_windows=int(y.sum()), kept=keep))
        print(info[-1], flush=True)
        if keep:
            Xs.append(X), ys.append(y), recs.append(np.full(len(y), name)), starts.append(start)
    out = dict(X=np.concatenate(Xs), y=np.concatenate(ys), recording=np.concatenate(recs),
               start=np.concatenate(starts), info=np.array(info, dtype=object))
    np.savez(p, **out)
    return out["X"], out["y"], out["recording"], out["start"], pd.DataFrame(info)


def features(name):
    p = cm.CACHE / f"siena_{name}_final.npy"
    if not p.exists():
        X, *_ = load()
        out = cm.extract(name, X, SFREQ, CH_MODERN, keep_layers=False, batch_size=32, chunk=1024)
        np.save(p, out["final"].astype(np.float32))
        print(name, out["final"].shape, flush=True)
    return cm.flat(np.load(p))


def simple_scores(X):
    p = cm.CACHE / "siena_simple.npz"
    if not p.exists():
        np.savez(p, std=X.std(-1).mean(1), line_length=np.abs(np.diff(X, axis=-1)).mean((1, 2)),
                 band_power=cm.band_power(X, SFREQ).astype(np.float32))
    d = np.load(p)
    return {k: d[k] for k in d.files}


def knn_scores(F, recording, start):
    """Per recording: mean distance to the K nearest reference windows (first REF_MIN minutes)."""
    out = np.full(len(F), np.nan)
    for r in np.unique(recording):
        m = np.flatnonzero(recording == r)
        ref = m[start[m] < REF_MIN * 60]
        R = torch.as_tensor(F[ref], dtype=torch.float32, device=cm.DEVICE)
        mu, sd = R.mean(0), R.std(0) + 1e-6
        R = (R - mu) / sd
        A = (torch.as_tensor(F[m], dtype=torch.float32, device=cm.DEVICE) - mu) / sd
        A = A / np.sqrt(F.shape[1])
        R = R / np.sqrt(F.shape[1])
        D = torch.cdist(A, R)
        D[np.isin(m, ref)] = torch.sort(D[np.isin(m, ref)], 1).values.roll(-1, 1)  # leave the window itself out
        out[m] = D.topk(K, largest=False).values.mean(1).cpu().numpy()
    return out


def auroc_per_recording(score, y, recording, start, scored_only=True):
    rows = {}
    for r in np.unique(recording):
        m = (recording == r) & ((start >= REF_MIN * 60) if scored_only else True)
        rows[r] = roc_auc_score(y[m], score[m])
    return rows


def main():
    X, y, recording, start, info = load()
    print(info.to_string(), flush=True)
    print(X.shape, "windows;", y.sum(), "seizure windows;", len(np.unique(recording)), "recordings", flush=True)
    simple = simple_scores(X)
    feats = {name: features(name) for name in cm.FM}
    feats["band power"] = simple["band_power"]
    del X
    rows = []
    for name, F in feats.items():
        for r, a in auroc_per_recording(knn_scores(F, recording, start), y, recording, start).items():
            rows.append(dict(task="seizure detection", setting="unsupervised kNN", model=name, recording=r, score=a))
    for name in ["std", "line_length"]:
        for r, a in auroc_per_recording(simple[name], y, recording, start).items():
            rows.append(dict(task="seizure detection", setting="no model", model=name.replace("_", " "),
                             recording=r, score=a))
    # supervised, leave one patient out
    patient = np.array([r.split("-")[0] for r in recording])
    for name, F in feats.items():
        prob = np.zeros(len(y))
        for p in np.unique(patient):
            tr, te = np.flatnonzero(patient != p), np.flatnonzero(patient == p)
            _, P, _ = cm.logreg_probe(F[tr], y[tr], patient[tr], F[te], Cs=(1e-4, 1e-3, 1e-2, 1e-1),
                                      return_scores=True)
            prob[te] = P[:, 1]
        for r, a in auroc_per_recording(prob, y, recording, start, scored_only=False).items():
            rows.append(dict(task="seizure detection", setting="supervised LOPO", model=name, recording=r, score=a))
        print(name, "done", flush=True)
    df = pd.DataFrame(rows)
    df["patient"] = df.recording.str.split("-").str[0]
    df.to_csv(cm.OUT / "results_siena.csv", index=False, float_format="%.4f")
    info.to_csv(cm.OUT / "siena_recordings.csv", index=False)
    print(df.pivot_table(index="model", columns="setting", values="score", aggfunc="mean").round(3))
    print(df.groupby(["setting", "model", "patient"]).score.mean().unstack().round(2).to_string())


if __name__ == "__main__":
    main()
