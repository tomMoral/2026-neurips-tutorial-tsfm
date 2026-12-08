"""Which block to probe, chosen without looking at the test subjects (nested cross-validation).

Outer loop, the same as every other result of the slides:
- BCI IV 2a (left/right, both sessions, EA): leave one subject out (9 folds);
- Sleep-EDF (76 subjects): the 5-fold GroupKFold of sleep.py (shuffled, seed 0).

Sleep: the probes are trained on 100 random epochs per training subject, as in ``sleep.py layers``
(tested on all the epochs of the test subjects).

Inner loop, on the training subjects of each outer fold only: 3-fold GroupKFold over the
subjects. Every (block, C) is scored on the inner validation folds; the best pair is refit on
all training subjects and scored once on the test subjects. The last block gets its own C
chosen the same way, for the comparison. Features are read from the caches of sleep.py and
bci.py (per-electrode tokens averaged over time).

Outputs (in this folder):
- val_layer_folds.csv: per outer fold, the chosen block and the test scores;
- val_layer_curves.csv: per block, the mean test score with C chosen on the inner folds;
- val_layer_summary.csv: per task and model, the means over the outer folds.

Run from the repository root::

    python slides/fig/eeg_probing/val_layer.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import common as cm  # noqa: E402

CS = (1e-3, 1e-2, 1e-1, 1.0)


def fit_path(Ftr, ytr, evals, K, max_iter):
    """Standardise on ``Ftr``, then the logistic path over CS (warm-started); predictions of each eval set.

    With more features than trials, the features are first rotated onto the n directions spanned by the
    training trials (SVD): an L2-penalised linear model only depends on these, so the fit is the same, faster.
    """
    A, E = cm._standardize(Ftr, evals)
    if A.shape[1] > A.shape[0]:
        _, _, Vt = torch.linalg.svd(A, full_matrices=False)
        A, E = A @ Vt.T, [e @ Vt.T for e in E]
    init, preds = None, []
    for C in CS:  # warm start from strong to weak regularisation
        init = cm._fit_logreg(A, ytr, C, K, init, max_iter=max_iter)
        preds.append([(e @ init[0] + init[1]).argmax(1) for e in E])
    return preds


def nested_scores(L, y, subject, outer, step=1, max_iter=300, train_mask=None):
    """val[k, layer, C] (mean over the inner folds) and test[k, layer, C] for each outer fold k.

    ``train_mask``: the training trials that may be used (all by default), e.g. a subsample per subject.
    """
    K = int(y.max()) + 1
    yt = torch.as_tensor(y, device=cm.DEVICE)
    layers = list(range(0, L.shape[1], step))
    val = np.zeros((len(outer), len(layers), len(CS)))
    test = np.zeros_like(val)
    for j, layer in enumerate(layers):
        F = cm.flat(np.asarray(L[:, layer], dtype=np.float32))
        for k, (tr, te) in enumerate(outer):
            if train_mask is not None:
                tr = tr[train_mask[tr]]
            inner = cm.inner_folds(subject[tr], 3)
            for itr, iva in inner:
                for c, (p,) in enumerate(fit_path(F[tr[itr]], yt[tr[itr]], [F[tr[iva]]], K, max_iter)):
                    val[k, j, c] += cm._bacc(yt[tr[iva]], p, K) / len(inner)
            for c, (p,) in enumerate(fit_path(F[tr], yt[tr], [F[te]], K, max_iter)):
                test[k, j, c] = cm._bacc(yt[te], p, K)
        print(f"  block {layer}: test {test[:, j].max(1).mean():.3f}", flush=True)
    return layers, val, test


def summarise(task, model, n_blocks, layers, val, test, fold_names):
    folds, curves = [], []
    for k, name in enumerate(fold_names):
        j, c = np.unravel_index(val[k].argmax(), val[k].shape)
        c_last = val[k, -1].argmax()
        folds.append(dict(task=task, model=model, fold=name, n_blocks=n_blocks, val_layer=layers[j],
                          test_at_val_layer=test[k, j, c], last_test=test[k, -1, c_last]))
    best_c = val.argmax(2)  # per fold and block, the C chosen on the inner folds
    per_layer = np.take_along_axis(test, best_c[..., None], 2)[..., 0].mean(0)
    for j, layer in enumerate(layers):
        curves.append(dict(task=task, model=model, layer=layer, n_layers=n_blocks, test=per_layer[j]))
    f = pd.DataFrame(folds)
    summary = dict(task=task, model=model, n_blocks=n_blocks,
                   val_layer=int(f.val_layer.median()),
                   val_layers=" ".join(map(str, f.val_layer)),
                   test_at_val_layer=f.test_at_val_layer.mean(), last_test=f.last_test.mean(),
                   oracle_layer=layers[int(per_layer.argmax())], oracle_test=per_layer.max())
    return folds, curves, summary


def run(task, loader, y, subject, outer, fold_names, step_of, out, train_mask=None):
    for name in cm.FM:
        print(task, name, flush=True)
        L = loader(name)
        layers, val, test = nested_scores(L, y, subject, outer, step=step_of(name), train_mask=train_mask)
        f, c, s = summarise(task, name, L.shape[1] - 1, layers, val, test, fold_names)
        out["folds"] += f
        out["curves"] += c
        out["summary"].append(s)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}, flush=True)
        del L


def run_bci(out):
    import bci

    _, _, y, subject, _, _ = bci.data()
    subjects = np.unique(subject)
    outer = [(np.flatnonzero(subject != s), np.flatnonzero(subject == s)) for s in subjects]
    run("motor imagery", lambda name: bci.features(name, layers=True), y, subject, outer,
        [f"S{s}" for s in subjects], lambda name: 1, out)


def run_sleep(out):
    import sleep

    y, subject, _ = sleep.meta()
    outer = sleep.outer_folds(subject)
    # as in sleep.py layers: 100 random training epochs per subject (tested on all the epochs)
    rng = np.random.default_rng(cm.SEED)
    sub = np.zeros(len(y), bool)
    for s in np.unique(subject):
        i = np.flatnonzero(subject == s)
        sub[rng.choice(i, min(100, len(i)), replace=False)] = True
    run("sleep staging", lambda name: np.load(cm.CACHE / f"sleep_{name}_layers.npy", mmap_mode="r"), y, subject,
        outer, [f"fold{k}" for k in range(len(outer))], lambda name: 2 if name == "REVE" else 1, out, train_mask=sub)


if __name__ == "__main__":
    out = {"folds": [], "curves": [], "summary": []}
    run_bci(out)
    run_sleep(out)
    pd.DataFrame(out["folds"]).to_csv(cm.OUT / "val_layer_folds.csv", index=False, float_format="%.4f")
    pd.DataFrame(out["curves"]).to_csv(cm.OUT / "val_layer_curves.csv", index=False, float_format="%.4f")
    pd.DataFrame(out["summary"]).to_csv(cm.OUT / "val_layer_summary.csv", index=False, float_format="%.3f")
    print(pd.DataFrame(out["summary"]).round(3).to_string())
