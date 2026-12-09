"""Shared code of the probing experiments: data, frozen encoders (every layer), GPU probes, style.

Run the experiment scripts from the repository root with the ml-time-series environment.

Frozen features. Every foundation model (FM) gives, for each trial, the tokens of
each electrode averaged over time, kept apart (flattened C x D), never averaged
over the electrodes:

- LaBraM: 200 Hz, units of 100 uV, windows of at most 10 s (their tokens averaged),
  electrode names.
- CBraMod: 200 Hz, units of 100 uV, the whole window.
- REVE: 200 Hz, z-scored per window jointly over channels and time, clipped at
  +-15, 3D positions from the names.
- Mantis (generic TSFM): each channel resampled to 512 points and embedded on its
  own, the "combined" token (class + mean) of the 3rd transformer layer, channels
  concatenated.

``extract`` returns the final features (the model's own output tokens) and the
output of every transformer block (index 0: the input of the first block, i.e.
the patch + position embedding), for the layer-wise probes.

Probes. Standardisation, then a multinomial logistic regression (class-balanced)
or a ridge regression, solved on the GPU (full batch, L-BFGS for the logistic
loss, the same objective as scikit-learn's ``LogisticRegression(C)``); the
regularisation is chosen by an inner cross-validation over the training subjects.
"""
import sys
import warnings
from math import ceil, gcd
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.signal import resample, resample_poly

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "slides/fig/eeg_multichannel"))
import tsfm_utils as tu  # noqa: E402

warnings.filterwarnings("ignore")
OUT = Path(__file__).parent
CACHE = ROOT / ".cache/eeg_probing"
CACHE.mkdir(parents=True, exist_ok=True)
DEVICE = tu.DEVICE
SEED = 0
FM = ["LaBraM", "CBraMod", "REVE", "Mantis"]
EEG_FM = ["LaBraM", "CBraMod", "REVE"]
MANTIS_V1 = {"Mantis-8M": "paris-noah/Mantis-8M", "MantisPlus": "paris-noah/MantisPlus"}

# --- Style (slides/fig/make_figures.py) ------------------------------------------
INK, MUTED, PRIMARY, ACCENT, RULE = "#24221d", "#716b5e", "#1f6f50", "#a8680f", "#c4b89a"
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "text.color": INK,
    "axes.edgecolor": RULE, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.transparent": True, "savefig.bbox": "tight",
})
COLORS = {"LaBraM": "#3b6fa8", "CBraMod": PRIMARY, "REVE": ACCENT, "Mantis": "#8a4f9e",
          "EEGNet": MUTED, "baseline": INK}


def seed_everything(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cached(name, fn):
    """``fn()`` -> dict of arrays, stored in ``CACHE/name.npz``."""
    path = CACHE / f"{name}.npz"
    if path.exists():
        d = np.load(path)
        return {k: d[k] for k in d.files}
    out = fn()
    np.savez(path, **out)
    return out


# --- Data ---------------------------------------------------------------------------

def sleep_ages():
    from mne.datasets.sleep_physionet import _utils

    d = pd.read_csv(_utils.AGE_SLEEP_RECORDS)
    d = d[(d.night == 1) & (d["record type"] == "PSG")]
    return dict(zip(d.subject, d.age))


def load_sleep():
    """Night 1 of the 76 subjects of Sleep-EDF Sleep Cassette (25-101 y), from the caches of eeg_embeddings.

    Returns ``X`` (n, 2, 3000) in uV at 100 Hz (Fpz-Cz, Pz-Oz), ``y`` the stage, ``subject``, ``age``.
    """
    src = ROOT / ".cache/eeg_embeddings"
    d = np.load(src / "data_nights.npz")
    first = d["night"] == 1
    e = np.load(src / "all_night1.npz")
    X = np.concatenate([d["X"][first], e["X"]]).astype(np.float32)
    y = np.concatenate([d["y"][first], e["y"]])
    subject = np.concatenate([d["subject"][first], e["subject"]])
    age = sleep_ages()
    return X, y, subject, np.array([age[s] for s in subject], dtype=float)


def ea(X, groups, reg=1e-6):
    """Euclidean alignment (He and Wu, 2019): whiten each group by its mean covariance."""
    from missing_channels import _fn

    out = np.empty_like(X)
    for g in np.unique(groups):
        m = groups == g
        R = np.einsum("nct,ndt->cd", X[m], X[m]) / (m.sum() * X.shape[-1])
        R = R + reg * np.trace(R) / len(R) * np.eye(len(R))
        out[m] = np.einsum("cd,ndt->nct", _fn(R, lambda w: w ** -.5), X[m])
    return out.astype(np.float32)


def load_bci():
    """BCI IV 2a, left/right hand, both sessions, 4 s after the cue at 200 Hz, 22 electrodes.

    Returns ``X`` (2592, 22, 800) in uV, ``Xea`` aligned per subject and session and
    rescaled to the overall std of ``X`` (so in uV-like units), ``y``, ``subject``, ``groups``
    (subject x session), channel names.
    """
    import missing_channels as mc

    X, y, subject, session = mc.load()
    groups = subject * 10 + session
    Xea = ea(X, groups) * X.std()
    return X, Xea.astype(np.float32), y, subject, groups, list(mc.CH)


# --- Frozen encoders, every layer ----------------------------------------------------

def to_200(X, sfreq):
    if sfreq == 200:
        return np.asarray(X, dtype=np.float32)
    g = gcd(200, int(sfreq))
    return resample_poly(X, 200 // g, int(sfreq) // g, axis=-1).astype(np.float32)


def prepare(name, X, sfreq):
    """Input of each FM from ``X`` (n, C, t) in uV."""
    if name.startswith("Mantis"):
        return resample(X, 512, axis=-1).astype(np.float32)
    X = to_200(X, sfreq)
    if name == "REVE":
        X = (X - X.mean((1, 2), keepdims=True)) / (X.std((1, 2), keepdims=True) + 1e-8)
        return np.clip(X, -15, 15).astype(np.float32)
    X = X[..., :X.shape[-1] // 200 * 200]
    return (X / 100).astype(np.float32)


class Encoder:
    """One frozen FM; ``__call__(X_prepared)`` -> final (n, C, D), layers (n, L+1, C, D)."""

    def __init__(self, name, ch_names, n_times_200=None):
        self.name, self.ch_names = name, list(ch_names)
        if name == "LaBraM":
            from braindecode.models import Labram

            self.model = Labram.from_pretrained("braindecode/labram-pretrained")
            self.blocks = self.model.blocks
        elif name == "CBraMod":
            from braindecode.models import CBraMod

            self.model = CBraMod.from_pretrained("braindecode/cbramod-pretrained")
            self.blocks = self.model.encoder.layers
        elif name == "REVE":
            from braindecode.models import REVE

            self.model = REVE.from_pretrained(
                "brain-bzh/reve-base", n_outputs=2, n_times=n_times_200, sfreq=200,
                chs_info=[{"ch_name": c} for c in self.ch_names], on_non_divisible="pad")
            self.blocks = self.model.transformer.layers
        elif name == "Mantis":
            from mantis.architecture import MantisV2

            net = MantisV2(device=DEVICE, return_transf_layer=-1, output_token="combined")
            self.model = net.from_pretrained("paris-noah/MantisV2")
            self.blocks = self.model.transf_unit.transformer.layers
        elif name in MANTIS_V1:
            # same architecture (MantisV1), two pretraining corpora: real series (Mantis-8M)
            # or the synthetic CauKer data (MantisPlus); MantisV2 is also pretrained on CauKer
            from mantis.architecture import MantisV1

            net = MantisV1(device=DEVICE, return_transf_layer=-1, output_token="combined")
            self.model = net.from_pretrained(MANTIS_V1[name])
            self.blocks = self.model.transf_unit.transformer.layers
        self.model.to(DEVICE).eval()
        self.n_layers = len(self.blocks)

    @torch.no_grad()
    def _labram(self, x):
        n, C, t = x.shape
        size = min(10, t // 200) * 200
        n_w = t // size
        w = x[..., :n_w * size].reshape(n, C, n_w, size).transpose(1, 2).reshape(n * n_w, C, size)
        outs = []
        hooks = [b.register_forward_hook(lambda m, i, o: outs.append(o)) for b in self.blocks]
        hooks.append(self.blocks[0].register_forward_pre_hook(lambda m, i: outs.insert(0, i[0])))
        try:
            final = self.model(w, ch_names=self.ch_names, return_features=True)["tokens"]
        finally:
            for h in hooks:
                h.remove()
        # outs: L+1 of (n*n_w, 1 + C*P, D); drop the class token, mean over patches and windows
        layers = torch.stack([o[:, 1:].unflatten(1, [C, -1]).mean(2) for o in outs], 1)
        layers = layers.reshape(n, n_w, *layers.shape[1:]).mean(1)
        return final.mean(2).reshape(n, n_w, C, -1).mean(1), layers

    @torch.no_grad()
    def _cbramod(self, x):
        outs = []
        hooks = [b.register_forward_hook(lambda m, i, o: outs.append(o)) for b in self.blocks]
        hooks.append(self.blocks[0].register_forward_pre_hook(lambda m, i: outs.insert(0, i[0])))
        try:
            final = self.model(x, return_features=True)["features"]
        finally:
            for h in hooks:
                h.remove()
        return final.mean(2), torch.stack([o.mean(2) for o in outs], 1)

    @torch.no_grad()
    def _reve(self, x):
        C = x.shape[1]
        pos = self.model.get_positions(self.ch_names).to(DEVICE)[None].expand(len(x), -1, -1)
        outs = self.model(x, pos=pos, return_output=True)  # L+1 of (n, C*P, D)
        layers = torch.stack([o.unflatten(1, [C, -1]).mean(2) for o in outs], 1)
        return layers[:, -1], layers  # the features of return_features are the last layer's output

    @torch.no_grad()
    def _mantis(self, x):
        n, C, t = x.shape
        z = self.model.tokgen_unit(x.reshape(n * C, 1, t))
        tu_ = self.model.transf_unit
        cls = tu_.cls_token[None, None].expand(len(z), 1, -1)
        h = torch.cat([z, cls], 1)[:, None]
        outs = [h]
        for layer in self.blocks:
            h = layer(h)
            outs.append(h)
        comb = [torch.cat([o[:, 0, -1], o[:, 0, :-1].mean(1)], 1).reshape(n, C, -1) for o in outs]
        layers = torch.stack(comb, 1)
        return layers[:, 3], layers  # final = output of the 3rd layer (index 2)

    @torch.no_grad()
    def _mantis_v1(self, x):
        """Same read-out as ``_mantis``; in V1 the class token comes first and a positional encoding is added."""
        n, C, t = x.shape
        z = self.model.tokgen_unit(x.reshape(n * C, 1, t))
        tu_ = self.model.transf_unit
        h = torch.cat([tu_.cls_token[None, None].expand(len(z), 1, -1), z], 1)
        h = tu_.pos_encoder(h.transpose(0, 1)).transpose(0, 1)
        outs = [h]
        for attn, ff in self.blocks:
            h = attn(h) + h
            h = ff(h) + h
            outs.append(h)
        comb = [torch.cat([o[:, 0], o[:, 1:].mean(1)], 1).reshape(n, C, -1) for o in outs]
        layers = torch.stack(comb, 1)
        return layers[:, 3], layers  # final = output of the 3rd layer (index 2), as for MantisV2

    def __call__(self, X, batch_size=64, keep_layers=True):
        fn = {"LaBraM": self._labram, "CBraMod": self._cbramod, "REVE": self._reve, "Mantis": self._mantis,
              **{m: self._mantis_v1 for m in MANTIS_V1}}[self.name]
        finals, layers = [], []
        for i in range(0, len(X), batch_size):
            f, l = fn(torch.as_tensor(X[i:i + batch_size]).to(DEVICE))
            finals.append(f.float().cpu().numpy())
            if keep_layers:
                layers.append(l.half().cpu().numpy())
        out = {"final": np.concatenate(finals)}
        if keep_layers:
            out["layers"] = np.concatenate(layers)
        return out


def extract(name, X, sfreq, ch_names, keep_layers=True, batch_size=64, chunk=4096):
    """Frozen features of ``X`` (n, C, t) in uV: {"final": (n, C, D), "layers": (n, L+1, C, D) float16}."""
    seed_everything()
    n_times_200 = int(round(X.shape[-1] * 200 / sfreq))
    enc = Encoder(name, ch_names, n_times_200)
    parts = []
    for i in range(0, len(X), chunk):
        parts.append(enc(prepare(name, np.asarray(X[i:i + chunk], dtype=np.float32), sfreq),
                         batch_size=batch_size, keep_layers=keep_layers))
    del enc
    torch.cuda.empty_cache()
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def flat(F):
    return F.reshape(len(F), -1)


# --- Baselines ------------------------------------------------------------------------

def band_power(X, sfreq):
    return tu.band_power(X, sfreq)


def eegnet_fit_predict(X_tr, y_tr, X_te, sfreq, n_outputs, steps=3000, min_epochs=20, max_epochs=200, seed=SEED,
                       batch_size=64):
    """EEGNet from scratch (braindecode), class-weighted loss, a budget of gradient steps."""
    from braindecode.models import EEGNet

    seed_everything(seed)
    scale = X_tr.std()
    n_epochs = int(min(max_epochs, max(min_epochs, ceil(steps / max(1, len(y_tr) // batch_size)))))
    model = EEGNet(n_chans=X_tr.shape[1], n_outputs=n_outputs, n_times=X_tr.shape[-1], sfreq=sfreq)
    model = tu.train_classifier(model, X_tr / scale, y_tr, n_epochs=n_epochs, batch_size=batch_size, seed=seed)
    pred = tu.predict_classifier(model, X_te / scale)
    del model
    torch.cuda.empty_cache()
    return pred


def csp_lda_fit_predict(X_tr, y_tr, X_te, sfreq):
    from mne.decoding import CSP
    from mne.filter import filter_data
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import make_pipeline

    f = lambda X: filter_data(X.astype(float), sfreq, 8, 30, verbose=False)  # noqa: E731
    clf = make_pipeline(CSP(n_components=6, log=True), LinearDiscriminantAnalysis()).fit(f(X_tr), y_tr)
    return clf.predict(f(X_te))


# --- GPU probes -------------------------------------------------------------------------

def _standardize(Ftr, Fte_list, n_pca=None):
    # in place on the GPU copies: wide features (MultiRocket, ~50k) on all the sleep epochs
    Ftr = torch.as_tensor(np.asarray(Ftr), dtype=torch.float32).to(DEVICE)
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    Ftr.sub_(mu).div_(sd)
    tes = [torch.as_tensor(np.asarray(F), dtype=torch.float32).to(DEVICE).sub_(mu).div_(sd) for F in Fte_list]
    if n_pca is not None and n_pca < min(Ftr.shape):
        _, _, V = torch.linalg.svd(Ftr, full_matrices=False)
        P = V[:n_pca].T
        Ftr, tes = Ftr @ P, [F @ P for F in tes]
        mu2, sd2 = Ftr.mean(0), Ftr.std(0) + 1e-6
        Ftr, tes = (Ftr - mu2) / sd2, [(F - mu2) / sd2 for F in tes]
    return Ftr, tes


def _fit_logreg(X, y, C, K, init=None, max_iter=500):
    """sklearn's objective / (C n): mean of the class-balanced cross-entropy + ||W||^2 / (2 C n)."""
    n, d = X.shape
    counts = torch.bincount(y, minlength=K).float()
    w = (n / (K * counts.clamp(min=1)))[y]
    W = torch.zeros(d, K, device=DEVICE) if init is None else init[0].clone()
    b = torch.zeros(K, device=DEVICE) if init is None else init[1].clone()
    W.requires_grad_(True)
    b.requires_grad_(True)
    lam = 1.0 / (C * n) * (2 if K == 2 else 1)  # two classes: the same as sklearn's single weight vector
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=max_iter, tolerance_grad=1e-7, tolerance_change=1e-10,
                            history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (torch.nn.functional.cross_entropy(X @ W + b, y, reduction="none") * w).mean() + 0.5 * lam * (W ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach(), b.detach()


def _bacc(y, pred, K):
    rec = [(pred[y == k] == k).float().mean() for k in range(K) if (y == k).any()]
    return torch.stack(rec).mean().item()


def inner_folds(groups, n_splits=3, seed=SEED):
    """GroupKFold over the training groups; with a single group, contiguous blocks."""
    from sklearn.model_selection import GroupKFold

    g = np.asarray(groups)
    if len(np.unique(g)) < 2:
        g = np.arange(len(g)) * n_splits // len(g)
    k = min(n_splits, len(np.unique(g)))
    return list(GroupKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(g)), groups=g))


def logreg_probe(Ftr, ytr, gtr, Fte, Cs=(1e-3, 1e-2, 1e-1, 1.0), n_pca=None, return_scores=False, n_inner=3,
                 max_iter=500):
    """Standardise (+ PCA), choose C by inner group CV (balanced accuracy), refit, predict ``Fte``."""
    K = int(max(ytr.max(), 1)) + 1
    ytr_t = torch.as_tensor(ytr, device=DEVICE)
    best_C = Cs[0]
    if len(Cs) > 1:
        scores = np.zeros(len(Cs))
        for tr, va in inner_folds(gtr, n_inner):
            A, (B,) = _standardize(Ftr[tr], [Ftr[va]], n_pca)
            init = None
            for j, C in enumerate(Cs):  # from strong to weak regularisation, warm-started
                init = _fit_logreg(A, ytr_t[tr], C, K, init, max_iter)
                pred = (B @ init[0] + init[1]).argmax(1)
                scores[j] += _bacc(ytr_t[va], pred, K)
            del A, B, init, pred  # free the GPU before the next fold (wide features)
            torch.cuda.empty_cache()
        best_C = Cs[int(np.argmax(scores))]
    A, (B,) = _standardize(Ftr, [Fte], n_pca)
    W, b = _fit_logreg(A, ytr_t, best_C, K, max_iter=max_iter)
    logits = B @ W + b
    pred = logits.argmax(1).cpu().numpy()
    if return_scores:
        return pred, logits.softmax(1).cpu().numpy(), best_C
    return pred, best_C


def _ridge_solutions(A, t, alphas):
    """Ridge on standardised ``A`` (n, d), centred target; one weight vector per alpha."""
    G = A.T @ A
    evals, evecs = torch.linalg.eigh(G.double())
    r = evecs.T @ (A.T @ t).double()
    return [(evecs @ (r / (evals + a))).float() for a in alphas]


def ridge_probe(Ftr, ytr, gtr, Fte, gte, alphas=tuple(np.logspace(0, 7, 15)), n_inner=5):
    """Ridge on epochs, scored on subject means (the mean of the epoch predictions of each subject).

    Returns the prediction of each test epoch, and the chosen alpha.
    """
    ytr_t = torch.as_tensor(ytr, dtype=torch.float32, device=DEVICE)

    def subject_mae(pred, y, g):
        df = pd.DataFrame({"p": pred, "y": y, "g": g}).groupby("g").mean()
        return np.abs(df.p - df.y).mean()

    scores = np.zeros(len(alphas))
    for tr, va in inner_folds(gtr, n_inner):
        A, (B,) = _standardize(Ftr[tr], [Ftr[va]])
        m = ytr_t[tr].mean()
        for j, w in enumerate(_ridge_solutions(A, ytr_t[tr] - m, alphas)):
            scores[j] += subject_mae((B @ w + m).cpu().numpy(), ytr[va], np.asarray(gtr)[va])
    alpha = alphas[int(np.argmin(scores))]
    A, (B,) = _standardize(Ftr, [Fte])
    m = ytr_t.mean()
    w = _ridge_solutions(A, ytr_t - m, [alpha])[0]
    return (B @ w + m).cpu().numpy(), alpha
