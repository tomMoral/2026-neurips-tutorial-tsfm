"""MultiRocket against Mantis on the four EEG tasks: random convolutions against a pretrained TSFM.

MultiRocket (Tan et al., 2022, aeon 1.5 defaults): 6,250 random dilated convolution kernels on
the signal and on its first difference, 4 pooling operators each, 49,728 features per window.
Multivariate: each kernel sums the convolutions of a random subset of the electrodes.
No pretraining, no labels: the dilations and the biases are drawn from 2,000 random windows
of the whole dataset (unsupervised, like the Euclidean alignment of the BCI signals).
Inputs are the signals given to the other models, at their own rate: sleep (2, 3000) at
100 Hz, BCI IV 2a EA signals (22, 800) at 200 Hz, Siena (19, 2000) at 200 Hz.

Then the same read-out and folds as the slides (mantis_versions.py): sleep staging (logistic
probe, 5 folds over subjects), age (subject-level ridge, 5 x 5 folds), BCI (leave one
subject out), Siena (unsupervised kNN per recording). Mantis is recomputed with the same code
from its cached features.

aeon needs NumPy <= 2.4 and numba, not in ml-time-series: the ``transform`` step runs in a
separate environment (``uv venv -p 3.12 rocket_env && uv pip install aeon==1.5.0``).

    python slides/fig/eeg_probing/multirocket.py dump        # ml-time-series: raw inputs to the cache
    rocket_env/bin/python slides/fig/eeg_probing/multirocket.py transform
    python slides/fig/eeg_probing/multirocket.py main        # ml-time-series: probes, results_multirocket.csv
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / ".cache/eeg_probing"
NAME = "MultiRocket"
MODELS = ["Mantis", NAME]
N_FIT = 2000


def inputs():
    return {"sleep": CACHE / "sleep_X.npy", "bci": CACHE / "bci_Xea.npy", "siena": CACHE / "siena.npz"}


def dump():
    sys.path.insert(0, str(Path(__file__).parent))
    import bci
    import common as cm

    p = inputs()
    if not p["sleep"].exists():
        np.save(p["sleep"], cm.load_sleep()[0])
    if not p["bci"].exists():
        np.save(p["bci"], bci.data()[1])
    for k, f in p.items():
        print(k, f, f.exists(), flush=True)


def transform(chunk=2000):
    from aeon.transformations.collection.convolution_based import MultiRocket

    for task, f in inputs().items():
        out = CACHE / f"{task}_{NAME}_final.npy"
        if out.exists():
            print(task, "cached", flush=True)
            continue
        X = np.load(f)["X"] if f.suffix == ".npz" else np.load(f, mmap_mode="r")
        rng = np.random.default_rng(0)
        fit = np.sort(rng.choice(len(X), min(N_FIT, len(X)), replace=False))
        start = time.perf_counter()
        t = MultiRocket(n_jobs=-1, random_state=0).fit(np.asarray(X[fit], dtype=np.float32))
        F = None
        for i in range(0, len(X), chunk):
            Fi = t.transform(np.asarray(X[i:i + chunk], dtype=np.float32)).astype(np.float32)
            if F is None:
                F = np.lib.format.open_memmap(out.with_suffix(".tmp.npy"), "w+", np.float32, (len(X), Fi.shape[1]))
            F[i:i + chunk] = Fi
            print(task, i + len(Fi), "/", len(X), f"{time.perf_counter() - start:.0f} s", flush=True)
        F.flush()
        del F
        out.with_suffix(".tmp.npy").rename(out)


def main():
    sys.path.insert(0, str(Path(__file__).parent))
    import pandas as pd

    import common as cm
    import mantis_versions as mv

    mv.MODELS = MODELS
    df = pd.DataFrame(mv.sleep_staging() + mv.age() + mv.motor_imagery() + mv.seizures())
    df.to_csv(cm.OUT / "results_multirocket.csv", index=False, float_format="%.4f")
    print(df.groupby(["task", "model"]).score.agg(["mean", "std"]).unstack("model").round(3).to_string())


if __name__ == "__main__":
    {"dump": dump, "transform": transform, "main": main}[sys.argv[1]]()
