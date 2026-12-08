"""Shortcut check on PhysioNet MI: probe the per-electrode features of frontal electrodes only
(Fp, AF: eye movements) against motor electrodes only (FC, C, CP rows), cross-subject 5 folds.

Uses the features cached by ``cross_dataset.py --step A``. Run from the repo root.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score as bacc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cross_dataset as cd  # noqa: E402

FRONTAL = ["Fp1", "Fpz", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8"]
MOTOR = ["FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
         "CP3", "CP1", "CPz", "CP2", "CP4"]

X, y, subject, names = cd.load_physionet()
folds = cd.group_folds(subject, 5, 0)
C = cd.CACHE
feats = {"Mantis + EA": np.load(C / "pn_Mantis_EA.npy"), "REVE (EA, multichannel)": np.load(C / "pn_REVE_EA_multi.npy"),
         "CBraMod (EA, multichannel)": np.load(C / "pn_CBraMod_EA_multi.npy"),
         "log-variance + EA": cd.log_var(cd.ea(X, subject))}
rows = []
for model, F in feats.items():
    F = F.reshape(len(X), len(names), -1).astype(np.float32)
    for subset, chs in {"all 64": names, "frontal 8": FRONTAL, "motor 17": MOTOR}.items():
        G = F[:, [names.index(c) for c in chs]].reshape(len(X), -1)
        acc = np.mean([bacc(y[te], cd.probe().fit(G[tr], y[tr]).predict(G[te])) for tr, te in folds])
        rows.append(dict(model=model, electrodes=subset, accuracy=acc))
        print(model, subset, round(acc, 3), flush=True)
df = pd.DataFrame(rows)
df.to_csv(Path(__file__).parent / "results_frontal_check.csv", index=False)
print(df.pivot_table(index="model", columns="electrodes", values="accuracy").round(3).to_string())
