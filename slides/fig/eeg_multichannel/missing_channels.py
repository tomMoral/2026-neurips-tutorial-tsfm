"""Missing electrodes at test time: EEG foundation models against a physics-based pipeline.

The question: when electrodes are missing at test time, are EEG foundation
models, with their own mechanism for a reduced montage, more robust than a
classical pipeline that interpolates the missing electrodes with physics
(Mellot et al., EUSIPCO 2024)?

Data: BCI Competition IV 2a (BNCI 2014-001), left against right hand, 22
electrodes, both sessions of the 9 subjects, the 4 s of imagery after the cue,
resampled to 200 Hz. Two evaluations: within subject (trained on session 1,
tested on session 2, mean over the 9 subjects) and cross-subject (3 folds of 3
test subjects, trained on both sessions of the 6 others). At test time, a
fraction of the electrodes is removed (10 random draws per fraction, the same
for every model), or a whole region (left hemisphere, central row).

1. Foundation models, native handling. The frozen encoder gets only the present
   electrodes: LaBraM with their names (the embeddings of the others are not
   used), CBraMod as fewer rows (its convolutional position code runs over the
   rows it gets), REVE with their 3D positions (4D Fourier code). Each signal is
   first aligned per subject and session with Euclidean alignment (EA, He and Wu
   2019) on the present electrodes, unsupervised. The tokens of each electrode
   are averaged over time. Two linear read-outs, both trained with electrode
   dropout (the frozen features of every training trial are computed on the full
   montage and on 3 random reduced montages, natively):

   - ``attentive``: montage-free. 4 learned queries attend over the tokens of the
     present electrodes, then a linear layer. It knows an electrode only from
     what its token says.
   - ``per electrode``: 22 slots of features, a logistic regression; the slot of
     a missing electrode gets its mean on the training set.

2. Mellot et al. pipeline: the missing electrodes are interpolated back to the
   full montage by field interpolation, as in their paper: a forward model of
   canonical sources (fsaverage cortex, ico-5, fixed orientations, 3-layer BEM,
   standard 10-05 positions), the present electrodes mapped to the sources by
   minimum norm with a Tikhonov regularisation of 1e-3, then to the missing
   electrodes (in average reference). MNE's own ``interpolate_bads(method="MNE")``
   uses a sphere model, and on these 22 central electrodes it gave interpolated
   channels anti-correlated with the truth in average reference, so it is not
   used. Then common average reference, 8-30 Hz, Ledoit-Wolf covariances,
   Riemannian re-centering per subject and session (unsupervised), tangent space
   and logistic regression, trained on the full montage. pyriemann is not
   installed: the few steps are written below. Sanity line: the same pipeline
   with spherical splines (MNE ``interpolate_bads``).

Secondary (``--finetune``): the three foundation models fine-tuned cross-subject
(10 epochs, head on features pooled over the electrodes, no alignment), fed
the present electrodes only.

Run from the repo root::

    python slides/fig/eeg_multichannel/missing_channels.py              # main, then plot
    python slides/fig/eeg_multichannel/missing_channels.py --finetune   # secondary
    python slides/fig/eeg_multichannel/missing_channels.py --plot       # plot from the csv

Frozen features and fine-tuned weights are cached in ``.cache/eeg_multichannel/``.
Scores go to ``results.csv`` (``results_finetune.csv``), figures next to this file.
"""
import argparse
import sys
import time
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import tsfm_utils as tu  # noqa: E402

OUT = Path(__file__).parent
CACHE = Path(".cache/eeg_multichannel")
CH = tu.MI_CHANNELS
SFREQ = 200
FOLDS = [[1, 4, 7], [2, 5, 8], [3, 6, 9]]
FRACTIONS = [0.0, 0.1, 0.25, 0.5, 0.75]
N_DRAWS = 10
N_AUGMENT = 3  # random reduced montages per training trial
REGIONS = {
    "left hemisphere": ["FC3", "FC1", "C5", "C3", "C1", "CP3", "CP1", "P1"],
    "central row": ["C5", "C3", "C1", "Cz", "C2", "C4", "C6"],
}
FOUNDATION = ["LaBraM", "CBraMod", "REVE"]
MELLOT = "field interp. + Riemann"
SPLINE = "spline interp. + Riemann"


# --- Data -------------------------------------------------------------------

def load():
    """Both sessions at 200 Hz, ``X`` (2592, 22, 800) in uV, labels, subject, session."""
    from scipy.signal import resample_poly

    data = [tu.load_motor_imagery(session=s) for s in "TE"]
    X = np.concatenate([d[0] for d in data])
    g = gcd(SFREQ, tu.MI_SFREQ)
    X = resample_poly(X, SFREQ // g, tu.MI_SFREQ // g, axis=-1).astype(np.float32)
    y = np.concatenate([d[1] for d in data])
    subject = np.concatenate([d[2] for d in data])
    session = np.concatenate([np.full(len(d[1]), i) for i, d in enumerate(data)])
    return X, y, subject, session


def masks():
    """(kind, fraction, draw, missing electrodes): the same draws for every model."""
    rng = np.random.default_rng(0)
    out = [("random", 0.0, 0, [])]
    for frac in FRACTIONS[1:]:
        n = int(round(frac * len(CH)))
        out += [("random", frac, d, sorted(rng.choice(CH, n, replace=False).tolist())) for d in range(N_DRAWS)]
    out += [(region, len(chs) / len(CH), 0, chs) for region, chs in REGIONS.items()]
    return out


def splits(subject, session):
    """(evaluation, name, train mask, test mask): 9 within-subject and 9 cross-subject (leave one subject out) splits."""
    out = [("within", f"S{s}", (subject == s) & (session == 0), (subject == s) & (session == 1))
           for s in range(1, 10)]
    out += [("cross", f"S{s}", subject != s, subject == s) for s in range(1, 10)]
    return out


_LEADFIELD = None


def leadfield():
    """EEG lead field of the 22 electrodes on fsaverage, (22, n_sources), fixed orientations."""
    global _LEADFIELD
    if _LEADFIELD is None:
        path = CACHE / "leadfield_fsaverage.npy"
        if not path.exists():
            import os

            import mne

            subjects = mne.datasets.fetch_fsaverage(verbose=False)
            info = mne.create_info(CH, SFREQ, "eeg")
            info.set_montage("standard_1005")
            fwd = mne.make_forward_solution(
                info, trans="fsaverage", src=os.path.join(subjects, "bem", "fsaverage-ico-5-src.fif"),
                bem=os.path.join(subjects, "bem", "fsaverage-5120-5120-5120-bem-sol.fif"), eeg=True, meg=False)
            fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True)
            np.save(path, fwd["sol"]["data"])
        _LEADFIELD = np.load(path)
    return _LEADFIELD


def car(X):
    return X - X.mean(1, keepdims=True)


def interpolate(X, missing, method, sfreq=SFREQ, reg=1e-3):
    """``X`` (n, 22, t) with the ``missing`` electrodes rebuilt, in common average reference.

    ``method="field"``: minimum-norm field interpolation through the fsaverage
    sources (Mellot et al.); ``"spline"``: spherical splines (MNE).
    """
    if method == "field":
        G = leadfield()
        mi = [CH.index(c) for c in missing]
        pi = [i for i in range(len(CH)) if i not in mi]
        ref = G[pi].mean(0)  # everything in the average reference of the present electrodes
        Gp, Gm = G[pi] - ref, G[mi] - ref
        K = Gp @ Gp.T
        W = Gm @ Gp.T @ np.linalg.inv(K + reg * np.trace(K) / len(pi) * np.eye(len(pi)))
        Z = X - X[:, pi].mean(1, keepdims=True)
        Z[:, mi] = np.einsum("mp,npt->nmt", W, Z[:, pi])
        return car(Z).astype(np.float32)
    import mne

    epochs = mne.EpochsArray(X.astype(float) * 1e-6, mne.create_info(CH, sfreq, "eeg"), verbose=False)
    epochs.set_montage("standard_1005")
    epochs.info["bads"] = list(missing)
    epochs.interpolate_bads(reset_bads=True, method={"eeg": method}, verbose=False)
    return car(epochs.get_data() * 1e6).astype(np.float32)


# --- SPD matrices -------------------------------------------------------------

def _fn(C, f):
    w, V = np.linalg.eigh(C)
    return (V * f(w)[..., None, :]) @ np.swapaxes(V, -1, -2)


def riemann_mean(C, n_iter=20):
    M = C.mean(0)
    for _ in range(n_iter):
        isq, sq = _fn(M, lambda w: w ** -.5), _fn(M, np.sqrt)
        T = _fn(isq @ C @ isq, np.log).mean(0)
        M = sq @ _fn(T, np.exp) @ sq
        if np.linalg.norm(T) < 1e-8:
            break
    return M


def riemann_features(X, groups):
    """Common average, 8-30 Hz, Ledoit-Wolf covariances, re-centered per group, tangent space at identity."""
    from mne.filter import filter_data
    from sklearn.covariance import ledoit_wolf

    Xb = filter_data(car(X).astype(float), SFREQ, 8, 30, verbose=False)
    C = np.stack([ledoit_wolf(x.T)[0] for x in Xb])
    for g in np.unique(groups):
        m = groups == g
        isq = _fn(riemann_mean(C[m]), lambda w: w ** -.5)
        C[m] = isq @ C[m] @ isq
    L = _fn(C, np.log)
    iu = np.triu_indices(len(CH))
    weight = np.where(iu[0] == iu[1], 1, np.sqrt(2))
    return L[:, iu[0], iu[1]] * weight


# --- Foundation models ----------------------------------------------------------

class Encoders:
    """The three frozen encoders. ``features(name, X, chs)``: (n, len(chs), D), tokens averaged over time."""

    def __init__(self, X, groups):
        from braindecode.models import CBraMod, Labram, REVE

        self.models = {
            "LaBraM": Labram.from_pretrained("braindecode/labram-pretrained"),
            "CBraMod": CBraMod.from_pretrained("braindecode/cbramod-pretrained"),
            "REVE": REVE.from_pretrained("brain-bzh/reve-base", n_outputs=2, n_times=X.shape[-1], sfreq=SFREQ,
                                         chs_info=[{"ch_name": c} for c in CH], on_non_divisible="pad"),
        }
        for m in self.models.values():
            m.to(tu.DEVICE).eval()
        # Covariance of each subject and session: EA on any montage uses its sub-matrix
        self.R = {g: np.einsum("nct,ndt->cd", X[groups == g], X[groups == g]) / ((groups == g).sum() * X.shape[-1])
                  for g in np.unique(groups)}
        self.scale = X.std()  # aligned signals are white: give them back the overall amplitude, in uV

    def align(self, X, group, chs):
        idx = [CH.index(c) for c in chs]
        R = self.R[group][np.ix_(idx, idx)]
        R = R + 1e-6 * np.trace(R) / len(R) * np.eye(len(R))
        return np.einsum("cd,ndt->nct", _fn(R, lambda w: w ** -.5), X[:, idx])

    def prepare(self, name, X):
        if name == "REVE":  # z-score over channels and time together, then clip
            X = (X - X.mean((1, 2), keepdims=True)) / (X.std((1, 2), keepdims=True) + 1e-8)
            return np.clip(X, -15, 15).astype(np.float32)
        return (X * self.scale / 100).astype(np.float32)  # LaBraM, CBraMod: units of 100 uV

    @torch.no_grad()
    def features(self, name, X, group, chs, batch_size=128):
        """``X`` (n, 22, t) of one subject and session; only the electrodes ``chs`` are read."""
        model = self.models[name]
        X = torch.as_tensor(self.prepare(name, self.align(X, group, chs)))
        kwargs = {"ch_names": list(chs)} if name == "LaBraM" else {}
        pos = model.get_positions(list(chs)).to(tu.DEVICE)[None] if name == "REVE" else None
        out = []
        for i in range(0, len(X), batch_size):
            xb = X[i:i + batch_size].to(tu.DEVICE)
            if pos is not None:
                kwargs = {"pos": pos.expand(len(xb), -1, -1)}
            out.append(model(xb, return_features=True, **kwargs)["tokens"].float().mean(2).cpu())
        return torch.cat(out).numpy()

    def montage_features(self, name, X, groups, chs):
        """(n, 22, D), NaN for the electrodes not in ``chs``."""
        out = None
        for g in np.unique(groups):
            m = groups == g
            F = self.features(name, X[m], g, chs)
            if out is None:
                out = np.full((len(X), len(CH), F.shape[-1]), np.nan, dtype=np.float32)
            out[np.ix_(m, [CH.index(c) for c in chs])] = F
        return out


def training_features(encoders, name, X, groups, seed=0, chunk=48):
    """The full montage, then ``N_AUGMENT`` copies on random reduced montages (1 to 16 electrodes removed)."""
    path = CACHE / f"train_{name}.npy"
    if path.exists():
        return np.load(path)
    rng = np.random.default_rng(seed)
    copies = [encoders.montage_features(name, X, groups, CH)]
    for _ in range(N_AUGMENT):
        F = np.full_like(copies[0], np.nan)
        for g in np.unique(groups):
            idx = np.flatnonzero(groups == g)
            for part in np.array_split(rng.permutation(idx), max(1, len(idx) // chunk)):
                n_missing = rng.integers(1, 17)
                chs = [c for c in CH if c not in set(rng.choice(CH, n_missing, replace=False))]
                F[np.ix_(part, [CH.index(c) for c in chs])] = encoders.features(name, X[part], g, chs)
        copies.append(F)
    out = np.stack(copies)  # (1 + N_AUGMENT, n, 22, D)
    np.save(path, out)
    return out


class Attentive(torch.nn.Module):
    """K learned queries attend over the tokens of the present electrodes, then a linear layer."""

    def __init__(self, dim, n_queries=4, dropout=.3):
        super().__init__()
        self.queries = torch.nn.Parameter(torch.randn(n_queries, dim) * .02)
        self.dropout = torch.nn.Dropout(dropout)
        self.head = torch.nn.Linear(n_queries * dim, 2)

    def forward(self, h, present):  # h (n, 22, D), present (n, 22)
        logits = torch.einsum("kd,ncd->nkc", self.queries, h) / h.shape[-1] ** .5
        weights = logits.masked_fill(~present[:, None], -1e9).softmax(-1)
        return self.head(self.dropout(torch.einsum("nkc,ncd->nkd", weights, h).flatten(1)))


def fit_attentive(F, y, n_steps, seed=0):
    """``F`` (n, 22, D) with NaN for missing electrodes. Returns a predict function."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    mu, sd = np.nanmean(F, (0, 1)), np.nanstd(F, (0, 1)) + 1e-6

    def tensors(F):
        present = ~np.isnan(F[..., 0])
        h = np.nan_to_num((F - mu) / sd)
        return torch.as_tensor(h, dtype=torch.float32), torch.as_tensor(present)

    h, present = tensors(F)
    y = torch.as_tensor(y)
    model = Attentive(F.shape[-1]).to(tu.DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    for _ in range(n_steps):
        idx = torch.randint(len(y), (128,), generator=gen)
        loss = torch.nn.functional.cross_entropy(model(h[idx].to(tu.DEVICE), present[idx].to(tu.DEVICE)),
                                                 y[idx].to(tu.DEVICE))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()

    @torch.no_grad()
    def predict(F):
        h, present = tensors(F)
        return model(h.to(tu.DEVICE), present.to(tu.DEVICE)).argmax(1).cpu().numpy()
    return predict


def fit_per_electrode(F, y):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # The imputer learns the training means: the slot of a missing electrode gets its mean
    probe = make_pipeline(SimpleImputer(strategy="mean", keep_empty_features=True), StandardScaler(),
                          LogisticRegression(C=0.1, max_iter=3000))
    probe.fit(F.reshape(len(F), -1), y)
    return lambda F: probe.predict(F.reshape(len(F), -1))


def fit_logistic(F, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    probe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(F, y)
    return probe.predict


# --- Main experiment ------------------------------------------------------------

def run():
    from sklearn.metrics import balanced_accuracy_score

    import mne

    mne.set_log_level("ERROR")
    CACHE.mkdir(parents=True, exist_ok=True)
    X, y, subject, session = load()
    groups = subject * 10 + session
    split_list = splits(subject, session)
    encoders = Encoders(X, groups)

    t = time.perf_counter()
    predictors = {}  # (model, split) -> predict(features)
    for name in FOUNDATION:
        A = training_features(encoders, name, X, groups)  # (1 + N_AUGMENT, n, 22, D)
        for ev, split, tr, te in split_list:
            F, yy = A[:, tr].reshape(-1, *A.shape[2:]), np.tile(y[tr], len(A))
            predictors[f"{name}, attentive", split] = fit_attentive(F, yy, n_steps=1500 if ev == "within" else 3000)
            predictors[f"{name}, per electrode", split] = fit_per_electrode(F, yy)
        print(f"{name}: features and probes in {time.perf_counter() - t:.0f} s", flush=True)
    R = riemann_features(X, groups)
    for ev, split, tr, te in split_list:
        predictors[MELLOT, split] = fit_logistic(R[tr], y[tr])
        predictors[SPLINE, split] = predictors[MELLOT, split]  # the same model, only the repair differs

    rows = []
    for kind, frac, draw, missing in masks():
        t = time.perf_counter()
        kept = [c for c in CH if c not in missing]
        feats = {}
        for name in FOUNDATION:
            F = encoders.montage_features(name, X, groups, kept)
            feats[f"{name}, attentive"] = feats[f"{name}, per electrode"] = F
        if missing:
            feats[MELLOT] = riemann_features(interpolate(X, missing, "field"), groups)
            feats[SPLINE] = riemann_features(interpolate(X, missing, "spline"), groups)
        else:
            feats[MELLOT] = feats[SPLINE] = R
        for ev, split, tr, te in split_list:
            for model, F in feats.items():
                score = balanced_accuracy_score(y[te], predictors[model, split](F[te]))
                rows.append(dict(evaluation=ev, split=split, model=model, kind=kind, fraction=frac, draw=draw,
                                 n_missing=len(missing), missing=" ".join(missing), balanced_accuracy=score))
        print(f"{kind} {frac:.2f} draw {draw}: {time.perf_counter() - t:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results.csv", index=False)
    return df


# --- Secondary: fine-tuned models -------------------------------------------

class Pooled(tu.FineTuned):
    """``tu.FineTuned`` with a head on features pooled over the electrodes, for any montage."""

    def __init__(self, name, **kwargs):
        super().__init__(name, **kwargs)
        if name == "CBraMod":
            self.head = torch.nn.Linear(200, self.head.out_features)

    def features(self, x):
        if self.name == "CBraMod":
            return self.encoder(x, return_features=True)["features"].mean((1, 2))
        if self.name == "REVE":
            pos = self.encoder.get_positions(self.ch_names).to(x.device)
            return self.encoder(x, pos=pos[None].expand(len(x), -1, -1), return_features=True)["embedding"]
        return super().features(x)  # LaBraM reads self.ch_names


def run_finetune():
    """Cross-subject, 250 Hz, no alignment, as in part 5 of 03-eeg-application.ipynb; present electrodes only."""
    from sklearn.metrics import balanced_accuracy_score

    sfreq = tu.MI_SFREQ
    data = [tu.load_motor_imagery(session=s) for s in "TE"]
    X = np.concatenate([d[0] for d in data])
    y = np.concatenate([d[1] for d in data])
    subject = np.concatenate([d[2] for d in data])
    rows = []
    for fold, test_subjects in enumerate(FOLDS):
        test = np.isin(subject, test_subjects)
        for name in FOUNDATION:
            path = CACHE / f"{name}_fold{fold}.pt"
            model = Pooled(name, n_outputs=2, sfreq=sfreq, ch_names=CH, n_times=X.shape[-1])
            if path.exists():
                model.load_state_dict(torch.load(path))
                model.to(tu.DEVICE).eval()
            else:
                model = tu.train_classifier(model, model.prepare(X[~test]), y[~test], n_epochs=10, lr=1e-4)
                torch.save(model.state_dict(), path)
            for kind, frac, draw, missing in masks():
                kept = [c for c in CH if c not in missing]
                model.ch_names = kept
                Xt = model.prepare(X[test][:, [CH.index(c) for c in kept]])
                score = balanced_accuracy_score(y[test], tu.predict_classifier(model, Xt, batch_size=64))
                rows.append(dict(evaluation="cross", split=f"fold{fold}", model=f"{name}, fine-tuned", kind=kind,
                                 fraction=frac, draw=draw, n_missing=len(missing), missing=" ".join(missing),
                                 balanced_accuracy=score))
            del model
        print(f"fold {fold} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results_finetune.csv", index=False)
    return df


# --- Figures ----------------------------------------------------------------

INK, MUTED, PRIMARY, ACCENT, RULE = "#24221d", "#716b5e", "#1f6f50", "#a8680f", "#c4b89a"
FM_COLORS = {"LaBraM": "#7a9e3b", "CBraMod": ACCENT, "REVE": PRIMARY}


def summarize(df):
    """Mean over the splits for each draw, then mean and std over the draws."""
    keys = ["evaluation", "model", "kind", "fraction"]
    per_draw = df.groupby(keys + ["draw"]).balanced_accuracy.mean()
    return per_draw.groupby(keys).agg(["mean", "std"]).reset_index()


def style():
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "text.color": INK,
        "axes.edgecolor": RULE, "axes.labelcolor": MUTED, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
        "savefig.transparent": True, "savefig.bbox": "tight",
    })
    return plt


def line(ax, s, ev, model, **kw):
    d = s[(s.evaluation == ev) & (s.model == model) & (s.kind == "random")].sort_values("fraction")
    if d.empty:
        return
    x, m, sd = 100 * d.fraction, d["mean"], d["std"].fillna(0)
    ax.plot(x, m, ms=2.5, lw=1.2, **kw)
    ax.fill_between(x, m - sd, m + sd, color=kw["color"], alpha=.12, lw=0)


def plot():
    plt = style()
    s = summarize(pd.read_csv(OUT / "results.csv"))
    probes = {"attentive": "FM read-out: attentive, montage-free", "per electrode": "FM read-out: 22 slots, mean-imputed"}
    for suffix, cols in {"": ["attentive", "per electrode"], "_attentive": ["attentive"]}.items():
        fig, axes = plt.subplots(2, len(cols), figsize=(3.4 * len(cols), 3.3), sharex=True, sharey=True,
                                 squeeze=False)
        for i, ev in enumerate(["within", "cross"]):
            for ax, probe in zip(axes[i], cols):
                line(ax, s, ev, MELLOT, color=INK, marker="o", label="field interp. + Riemann (Mellot et al.)")
                line(ax, s, ev, SPLINE, color=MUTED, ls=":", marker=".", label="spline interp. + Riemann")
                for name, color in FM_COLORS.items():
                    line(ax, s, ev, f"{name}, {probe}", color=color, marker="s", label=f"{name}, native")
                ax.axhline(.5, color=RULE, lw=.8, ls="--")
                ax.set_xticks([0, 25, 50, 75])
                if i == 0:
                    ax.set_title(probes[probe], fontsize=8, color=MUTED)
                if i == 1:
                    ax.set_xlabel("electrodes removed at test time (%)", fontsize=7.5)
            axes[i, 0].set_ylabel(f"{ev}-subject\nbalanced accuracy", fontsize=7.5)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.tight_layout(h_pad=.6, rect=(0, .07, 1, 1))
        fig.legend(handles, labels, frameon=False, fontsize=7, loc="lower center", ncol=3,
                   bbox_to_anchor=(.5, -.03))
        fig.savefig(OUT / f"missing_channels{suffix}.pdf")

    table = s.pivot_table(index=["evaluation", "model"], columns=["kind", "fraction"], values="mean").round(3)
    print(table.to_string(), "\n")
    table.to_csv(OUT / "summary.csv")

    path = OUT / "results_finetune.csv"
    if path.exists():
        f = summarize(pd.read_csv(path))
        fig, ax = plt.subplots(figsize=(3.2, 2))
        line(ax, s, "cross", MELLOT, color=INK, marker="o", label="field interp. + Riemann")
        for name, color in FM_COLORS.items():
            line(ax, f, "cross", f"{name}, fine-tuned", color=color, marker="s", label=f"{name}, fine-tuned")
        ax.axhline(.5, color=RULE, lw=.8, ls="--")
        ax.set_xticks([0, 25, 50, 75])
        ax.set_xlabel("electrodes removed (%)", fontsize=7.5)
        ax.set_ylabel("cross-subject\nbalanced accuracy", fontsize=7.5)
        ax.legend(frameon=False, fontsize=6.5, loc="center left", bbox_to_anchor=(1, .5))
        fig.savefig(OUT / "missing_channels_finetune.pdf")
        table = f.pivot_table(index=["evaluation", "model"], columns=["kind", "fraction"], values="mean").round(3)
        print(table.to_string())
        table.to_csv(OUT / "summary_finetune.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true", help="only plot, from the csv files")
    parser.add_argument("--finetune", action="store_true", help="the secondary experiment, fine-tuned models")
    args = parser.parse_args()
    if not args.plot:
        run_finetune() if args.finetune else run()
    plot()
