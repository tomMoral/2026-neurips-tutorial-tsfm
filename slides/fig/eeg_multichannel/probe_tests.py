"""Two probing tests of the EEG foundation models on BCI IV 2a, left vs right hand.

Same setup as ``missing_channels.py``: 200 Hz, 4 s after the cue, both
sessions; within subject (session 1 -> 2) and cross-subject (leave one subject
out). Frozen encoders. Features: the tokens of each electrode averaged
over time, 22 slots in the original electrode order, StandardScaler and
logistic regression, C in {1e-4..1} by inner 3-fold CV over the training
subjects (the probe of eeg_probing/common.py, as for every result of the slides). REVE input z-scored over channels and time
together, clipped at 15; LaBraM and CBraMod in units of 100 uV.

Test 1, mirror. The probe is trained on the normal montage. At test time the
signals stay in their rows, but the model is given mirrored positions:

- REVE: the x coordinate (left-right) of the 3D positions is negated;
- LaBraM: the names of homologous electrodes are swapped (C3 <-> C4, ...),
  midline names unchanged;
- CBraMod has no absolute position, only the order of the rows under its
  convolutional position code. The rows of homologous electrodes are swapped
  in the input (the C3 signal goes to the row of C4 and back), and the output
  tokens are swapped back, so that each slot still holds the token of the same
  signal: only its neighbourhood in the grid changed.

Control: the signals of homologous electrodes are swapped with the names and
positions unchanged, for the FMs and for CSP + LDA, Riemann (tangent space)
and log-variance. A spatially aware decoder should then flip its predictions.
We report the accuracy and the fraction of predictions that differ from the
normal montage.

Test 2, single channel. Each FM is run on each electrode alone (one row, with
its true name or position), and the 22 per-electrode features are concatenated;
compared to the full forward pass. The input scaling is computed on the whole
window before splitting the channels. With and without Euclidean alignment
(EA mixes channels: it is a spatial whitening). References: Mantis (each
channel embedded alone, concatenated) and the log-variance in 8-30 Hz.

Run from the repo root: ``python slides/fig/eeg_multichannel/probe_tests.py``
(add ``--mirror`` to also run test 1, dropped from the slides).
Features are cached in ``.cache/eeg_multichannel/tests/``.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import missing_channels as mc  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eeg_probing"))
import common as cm  # noqa: E402
import tsfm_utils as tu  # noqa: E402

CACHE = Path(".cache/eeg_multichannel/tests")
CH = mc.CH
PAIRS = [("FC3", "FC4"), ("FC1", "FC2"), ("C5", "C6"), ("C3", "C4"), ("C1", "C2"),
         ("CP3", "CP4"), ("CP1", "CP2"), ("P1", "P2")]
SWAP = {**{a: b for a, b in PAIRS}, **{b: a for a, b in PAIRS}}
PERM = [CH.index(SWAP.get(c, c)) for c in CH]  # row i takes the signal of the homologous electrode


def ea(X, groups):
    out = np.empty_like(X)
    for g in np.unique(groups):
        m = groups == g
        R = np.einsum("nct,ndt->cd", X[m], X[m]) / (m.sum() * X.shape[-1])
        out[m] = np.einsum("cd,ndt->nct", mc._fn(R + 1e-6 * np.trace(R) / len(R) * np.eye(len(R)),
                                                 lambda w: w ** -.5), X[m])
    return out.astype(np.float32)


class FM:
    def __init__(self, n_times):
        from braindecode.models import CBraMod, Labram, REVE

        self.models = {
            "LaBraM": Labram.from_pretrained("braindecode/labram-pretrained"),
            "CBraMod": CBraMod.from_pretrained("braindecode/cbramod-pretrained"),
            "REVE": REVE.from_pretrained("brain-bzh/reve-base", n_outputs=2, n_times=n_times, sfreq=mc.SFREQ,
                                         chs_info=[{"ch_name": c} for c in CH], on_non_divisible="pad"),
        }
        for m in self.models.values():
            m.to(tu.DEVICE).eval()

    @staticmethod
    def prepare(name, X, scale):
        if name == "REVE":
            X = (X - X.mean((1, 2), keepdims=True)) / (X.std((1, 2), keepdims=True) + 1e-8)
            return np.clip(X, -15, 15).astype(np.float32)
        return (X * scale / 100).astype(np.float32)

    @torch.no_grad()
    def tokens(self, name, X, names=None, pos=None, batch_size=128):
        """``X`` prepared (n, c, t) -> (n, c, D), the tokens averaged over time."""
        model, X = self.models[name], torch.as_tensor(X)
        names = list(CH) if names is None else list(names)
        if name == "REVE" and pos is None:
            pos = model.get_positions(names)
        out = []
        for i in range(0, len(X), batch_size):
            xb = X[i:i + batch_size].to(tu.DEVICE)
            kw = {}
            if name == "LaBraM":
                kw = {"ch_names": names}
            elif name == "REVE":
                kw = {"pos": pos.to(tu.DEVICE)[None].expand(len(xb), -1, -1)}
            out.append(model(xb, return_features=True, **kw)["tokens"].float().mean(2).cpu())
        return torch.cat(out).numpy()


def cached(key, fn):
    path = CACHE / f"{key}.npy"
    if path.exists():
        return np.load(path)
    out = fn()
    np.save(path, out)
    return out


def probe():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))


def log_var(X):
    from mne.filter import filter_data

    return np.log(filter_data(X.astype(float), mc.SFREQ, 8, 30, verbose=False).var(-1))


def main():
    import mne
    from sklearn.metrics import balanced_accuracy_score as bacc

    mne.set_log_level("ERROR")
    CACHE.mkdir(parents=True, exist_ok=True)
    X, y, subject, session = mc.load()
    groups = subject * 10 + session
    splits = mc.splits(subject, session)
    scale = X.std()
    fm = FM(X.shape[-1])
    inputs = {"EA": ea(X, groups), "no EA": X}

    flat = lambda F: F.reshape(len(F), -1)  # noqa: E731
    if "--mirror" in sys.argv:
        mirror_test(X, y, groups, splits, fm, scale, inputs, flat)
    single_channel_test(X, y, subject, groups, splits, fm, scale, inputs, flat)


def mirror_test(X, y, groups, splits, fm, scale, inputs, flat):
    from sklearn.metrics import balanced_accuracy_score as bacc

    # --- Test 1: mirror --------------------------------------------------------
    test1 = {}  # model -> condition -> features (n, ...)
    XE = inputs["EA"]
    for name in mc.FOUNDATION:
        P = fm.prepare(name, XE, scale)
        normal = cached(f"{name}_EA_multi", lambda: fm.tokens(name, P))
        if name == "REVE":
            pos = fm.models["REVE"].get_positions(list(CH)).clone()
            pos[:, 0] = -pos[:, 0]
            mirrored = cached("REVE_EA_mirror_pos", lambda: fm.tokens(name, P, pos=pos))
        elif name == "LaBraM":
            mirrored = cached("LaBraM_EA_mirror_names", lambda: fm.tokens(name, P, names=[SWAP.get(c, c) for c in CH]))
        else:  # CBraMod: swap the rows in the input, swap the tokens back
            mirrored = cached("CBraMod_EA_mirror_rows", lambda: fm.tokens(name, P[:, PERM])[:, PERM])
        swapped = cached(f"{name}_EA_swap_signals", lambda: fm.tokens(name, P[:, PERM]))
        test1[name] = {"normal": flat(normal), "mirrored positions": flat(mirrored), "swapped signals": flat(swapped)}
    test1["log-variance"] = {"normal": log_var(XE), "swapped signals": log_var(XE[:, PERM])}
    R = mc.riemann_features(X, groups)
    test1["Riemann"] = {"normal": R, "swapped signals": mc.riemann_features(X[:, PERM], groups)}

    from mne.filter import filter_data
    band = filter_data(X.astype(float), mc.SFREQ, 8, 30, verbose=False)
    rows = []
    for ev, split, tr, te in splits:
        for model, conds in test1.items():
            clf = (mc.fit_logistic if model == "Riemann" else (lambda F, yy: probe().fit(F, yy).predict))(
                conds["normal"][tr], y[tr])
            ref = clf(conds["normal"][te])
            for cond, F in conds.items():
                pred = clf(F[te])
                rows.append(dict(test="mirror", model=model, condition=cond, evaluation=ev, split=split,
                                 accuracy=bacc(y[te], pred), flipped=np.mean(pred != ref)))
        from mne.decoding import CSP
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.pipeline import make_pipeline
        c = make_pipeline(CSP(n_components=6, log=True), LinearDiscriminantAnalysis()).fit(band[tr], y[tr])
        ref = c.predict(band[te])
        for cond, B in {"normal": band, "swapped signals": band[:, PERM]}.items():
            pred = c.predict(B[te])
            rows.append(dict(test="mirror", model="CSP + LDA", condition=cond, evaluation=ev, split=split,
                             accuracy=bacc(y[te], pred), flipped=np.mean(pred != ref)))
    t1 = pd.DataFrame(rows)
    t1.to_csv(mc.OUT / "results_mirror.csv", index=False)
    print(t1.groupby(["model", "condition", "evaluation"])[["accuracy", "flipped"]].mean().round(3).to_string(), "\n",
          flush=True)



def single_channel_test(X, y, subject, groups, splits, fm, scale, inputs, flat):
    from sklearn.metrics import balanced_accuracy_score as bacc

    # --- Test 2: single channel ------------------------------------------------
    feats = {}
    for prep, Xp in inputs.items():
        tag = prep.replace(" ", "")
        for name in mc.FOUNDATION:
            P = fm.prepare(name, Xp, scale)  # scaling on the whole window, before splitting
            feats[name, "multichannel", prep] = flat(cached(f"{name}_{tag}_multi", lambda: fm.tokens(name, P)))
            feats[name, "single-channel", prep] = flat(cached(f"{name}_{tag}_single", lambda: np.concatenate(
                [fm.tokens(name, P[:, [i]], names=[c]) for i, c in enumerate(CH)], axis=1)))
        feats["Mantis", "single-channel", prep] = cached(f"Mantis_{tag}", lambda: tu.mantis_embed(Xp))
        feats["log-variance", "single-channel", prep] = log_var(Xp)
    rows = []
    for (model, mode, prep), F in feats.items():
        for ev, split, tr, te in splits:
            g = subject[tr] if len(np.unique(subject[tr])) >= 2 else groups[tr]
            pred, _ = cm.logreg_probe(F[tr], y[tr], g, F[te], Cs=(1e-4, 1e-3, 1e-2, 1e-1, 1.0))
            rows.append(dict(test="single", model=model, mode=mode, alignment=prep, evaluation=ev, split=split,
                             accuracy=bacc(y[te], pred), n_features=F.shape[1]))
    t2 = pd.DataFrame(rows)
    t2.to_csv(mc.OUT / "results_single_channel.csv", index=False)
    print(t2.pivot_table(index=["model", "mode"], columns=["alignment", "evaluation"], values="accuracy").round(3)
          .to_string())


if __name__ == "__main__":
    main()
