"""What do EEG embeddings encode: the sleep stage or the subject?

Sleep-EDF as in 03-eeg-application.ipynb: 10 young subjects (25-34 years) and
10 old subjects (85-101 years, subjects 60 to 71), both nights when available.

Step 1, extraction. For each foundation model, several ways to turn its tokens
``(n, n_chans, n_patches, dim)`` into one vector per epoch (pooled over the
channels, or per channel with the mean, or mean and std, over time; input
normalisation; layer for Mantis). Each is scored by the stage probe on unseen
subjects of night 1 (GroupKFold over the 20 subjects); the best is kept.

Step 2, analysis, with the chosen representation of each model, on the raw
signals and after CMMN (one filter per recording):

1. subject identification by a linear probe (chance 1/20): epochs of night 1
   split in 5 folds stratified by subject and stage; a contiguous fifth of each
   night held out; N2 only; and **trained on night 1, tested on night 2**, so that
   the subject is not the recording. Also after PCA to 64 dimensions, fitted
   inside the folds, so that representations of different sizes compare fairly;
2. KMeans (k = 20 and k = 5) against the subjects and the stages, ARI and NMI,
   also within N2, and silhouettes;
3. young against old, on unseen subjects;
4. t-SNE maps coloured by subject and by stage;
5. the cost of the subject shift for the stage probe.

Run from the repository root:

    python slides/fig/eeg_embeddings/embeddings.py

Tokens and embeddings are cached in .cache/eeg_embeddings/, results and figures
land next to this file.
"""
import sys
import time
import warnings
from math import gcd
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.signal import resample, resample_poly
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import (adjusted_rand_score, balanced_accuracy_score,
                             normalized_mutual_info_score, silhouette_score)
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit, StratifiedKFold,
                                     cross_val_predict)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path.cwd()))
import tsfm_utils as tu  # noqa: E402

warnings.filterwarnings("ignore")
OUT = Path(__file__).parent
CACHE = Path(".cache/eeg_embeddings")
CACHE.mkdir(parents=True, exist_ok=True)
SEED = 0
SFREQ = 100
N_PCA = 64
MODELS = ["EEGNet", "LaBraM", "CBraMod", "REVE", "Mantis"]  # band power: see --metrics
FOUNDATION = ["LaBraM", "CBraMod", "REVE", "Mantis"]
N2 = tu.SLEEP_STAGES.index("N2")
REVE_RECIPE = "z joint, per-channel mean"
DEVICE = tu.DEVICE

INK, MUTED, PRIMARY, ACCENT, RULE = "#24221d", "#716b5e", "#1f6f50", "#a8680f", "#c4b89a"
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "text.color": INK,
    "axes.edgecolor": RULE, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.transparent": True, "savefig.bbox": "tight",
})


def seed_everything(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --- Data -------------------------------------------------------------------

def load_sleep_nights(subjects, recording=(1, 2)):
    """``tu.load_sleep_data`` with both nights: also returns the night of each epoch."""
    import mne
    from mne.datasets.sleep_physionet.age import fetch_data

    mne.set_log_level("WARNING")
    files = fetch_data(subjects=list(subjects), recording=list(recording), on_missing="warn")
    X, y, subject, night = [], [], [], []
    for psg_file, hypnogram_file in files:
        raw = mne.io.read_raw_edf(psg_file, include=tu.SLEEP_CHANNELS, preload=True)
        raw.set_annotations(mne.read_annotations(hypnogram_file), emit_warning=False)
        sleep = [a for a in raw.annotations
                 if a["description"] not in ("Sleep stage W", "Sleep stage ?", "Movement time")]
        tmin = max(sleep[0]["onset"] - 30 * 60, 0)
        tmax = min(sleep[-1]["onset"] + sleep[-1]["duration"] + 30 * 60, raw.times[-1])
        raw.crop(tmin, tmax)
        events, event_id = mne.events_from_annotations(
            raw, event_id={k: i for i, k in enumerate(tu.ANNOTATION_TO_STAGE)},
            chunk_duration=tu.SLEEP_EPOCH_SECONDS,
        )
        epochs = mne.Epochs(
            raw, events, event_id, tmin=0, tmax=tu.SLEEP_EPOCH_SECONDS - 1 / raw.info["sfreq"],
            baseline=None, preload=True, on_missing="ignore",
        )
        id_to_stage = {v: tu.ANNOTATION_TO_STAGE[k] for k, v in event_id.items()}
        y_night = np.array([tu.SLEEP_STAGES.index(id_to_stage[e]) for e in epochs.events[:, 2]])
        name = Path(psg_file).name  # SC4ssN..., ss the subject, N the night
        X.append(epochs.get_data(units="uV").astype(np.float32))
        y.append(y_night)
        subject.append(np.full(len(y_night), int(name[3:5])))
        night.append(np.full(len(y_night), int(name[5])))
    return np.concatenate(X), np.concatenate(y), np.concatenate(subject), np.concatenate(night)


def load_data():
    path = CACHE / "data_nights.npz"
    if path.exists():
        d = np.load(path)
        return d["X"], d["y"], d["subject"], d["night"]
    X, y, subject, night = load_sleep_nights(list(range(10)) + list(range(60, 72)))
    np.savez(path, X=X, y=y, subject=subject, night=night)
    return X, y, subject, night


# --- Foundation model tokens --------------------------------------------------

def to_200(X):
    g = gcd(200, SFREQ)
    return resample_poly(X, 200 // g, SFREQ // g, axis=-1)


def pool_tokens(tokens):
    """Tokens ``(n, C, P, D)`` -> the mean and the std over the patches, ``(n, C, D)`` each."""
    return tokens.mean(2), tokens.std(2)


@torch.no_grad()
def labram_tokens(X, batch_size=128):
    """Inputs as in LaBraM: 200 Hz, units of 100 µV, windows of 10 s (3 per epoch)."""
    from braindecode.models import Labram

    model = Labram.from_pretrained("braindecode/labram-pretrained").to(DEVICE).eval()
    Xr = to_200(X) / 100
    n, c, t = Xr.shape
    n_w = t // 2000
    W = torch.as_tensor(Xr[..., :n_w * 2000].reshape(n, c, n_w, 2000).transpose(0, 2, 1, 3).reshape(-1, c, 2000),
                        dtype=torch.float32)
    emb, mean, std = [], [], []
    step = batch_size * n_w
    for i in range(0, len(W), step):
        o = model(W[i:i + step].to(DEVICE), ch_names=["FPZ", "PZ"], return_features=True)
        tok = o["tokens"]  # (b * n_w, C, P, D)
        b = tok.shape[0] // n_w
        tok = tok.reshape(b, n_w, c, tok.shape[2], -1).transpose(1, 2).reshape(b, c, -1, tok.shape[-1])
        m, s = pool_tokens(tok)
        emb.append(o["embedding"].reshape(b, n_w, -1).mean(1).cpu()), mean.append(m.cpu()), std.append(s.cpu())
    return {"embedding": torch.cat(emb).numpy(), "mean": torch.cat(mean).numpy(), "std": torch.cat(std).numpy()}


@torch.no_grad()
def cbramod_tokens(X, batch_size=64):
    """Inputs as in CBraMod: 200 Hz, units of 100 µV, the whole 30 s epoch."""
    from braindecode.models import CBraMod

    model = CBraMod.from_pretrained("braindecode/cbramod-pretrained").to(DEVICE).eval()
    Xr = to_200(X) / 100
    Xr = torch.as_tensor(Xr[..., :Xr.shape[-1] // 200 * 200], dtype=torch.float32)
    mean, std = [], []
    for i in range(0, len(Xr), batch_size):
        m, s = pool_tokens(model(Xr[i:i + batch_size].to(DEVICE), return_features=True)["features"])
        mean.append(m.cpu()), std.append(s.cpu())
    mean = torch.cat(mean).numpy()
    return {"embedding": mean.mean(1), "mean": mean, "std": torch.cat(std).numpy()}


@torch.no_grad()
def reve_tokens(X, joint, batch_size=64):
    """REVE at 200 Hz; z-score per channel (the tsfm_utils helper) or jointly over channels and time
    (the REVE recipe), clipped at 15."""
    from braindecode.models import REVE

    Xr = to_200(X)
    axis = (-2, -1) if joint else -1
    Xr = (Xr - Xr.mean(axis, keepdims=True)) / (Xr.std(axis, keepdims=True) + 1e-8)
    Xr = torch.as_tensor(np.clip(Xr, -15, 15), dtype=torch.float32)
    model = REVE.from_pretrained(
        "brain-bzh/reve-base", n_outputs=2, n_times=Xr.shape[-1], sfreq=200,
        chs_info=[{"ch_name": c} for c in ["Fpz", "Pz"]], on_non_divisible="pad",
    ).to(DEVICE).eval()
    emb, mean, std = [], [], []
    for i in range(0, len(Xr), batch_size):
        o = model(Xr[i:i + batch_size].to(DEVICE), return_features=True)
        m, s = pool_tokens(o["features"])
        emb.append(o["embedding"].cpu()), mean.append(m.cpu()), std.append(s.cpu())
    return {"embedding": torch.cat(emb).numpy(), "mean": torch.cat(mean).numpy(), "std": torch.cat(std).numpy()}


@torch.no_grad()
def mantis_features(X, layer, batch_size=256):
    from mantis.architecture import MantisV2
    from mantis.trainer import MantisTrainer

    network = MantisV2(device=DEVICE, return_transf_layer=layer, output_token="combined")
    network = network.from_pretrained("paris-noah/MantisV2")
    return MantisTrainer(device=DEVICE, network=network).transform(
        resample(X, 512, axis=-1).astype(np.float32), batch_size=batch_size)


def extraction_variants(name, X):
    """All the candidate representations of one foundation model, ``{label: (n, d)}``."""
    flat = lambda a: a.reshape(len(a), -1)  # noqa: E731
    if name == "Mantis":
        return {"layer 3, channels concatenated (helper)": mantis_features(X, 2),
                "last layer, channels concatenated": mantis_features(X, -1)}
    if name == "REVE":
        a, b = reve_tokens(X, joint=False), reve_tokens(X, joint=True)
        return {"z per channel, pooled (helper)": a["embedding"],
                "z per channel, per-channel mean": flat(a["mean"]),
                "z joint, pooled": b["embedding"],
                "z joint, per-channel mean": flat(b["mean"]),
                "z joint, per-channel mean+std": np.concatenate([flat(b["mean"]), flat(b["std"])], 1)}
    t = labram_tokens(X) if name == "LaBraM" else cbramod_tokens(X)
    label = "pooled (helper)" if name == "CBraMod" else "pooled embedding (helper)"
    return {label: t["embedding"],
            "per-channel mean": flat(t["mean"]),
            "per-channel mean+std": np.concatenate([flat(t["mean"]), flat(t["std"])], 1)}


def variants_cached(name, X, tag):
    path = CACHE / f"variants_{name}_{tag}.npz"
    if path.exists():
        d = np.load(path)
        return {k: d[k] for k in d.files}
    seed_everything()
    start = time.perf_counter()
    v = {k: z.astype(np.float32) for k, z in extraction_variants(name, X).items()}
    np.savez(path, **v)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"  {name} ({tag}): {', '.join(f'{k} {z.shape[1]}' for k, z in v.items())}, "
          f"{time.perf_counter() - start:.0f} s", flush=True)
    return v


def eegnet_features(X, y, train, tag):
    """EEGNet trained on the stages as in the notebook, features before its classifier."""
    path = CACHE / f"eegnet_{tag}.npz"
    if path.exists():
        d = np.load(path)
        return d["Z"], d["pred"]
    from braindecode.models import EEGNet

    seed_everything()
    scale = X[train].std()
    model = EEGNet(n_chans=2, n_outputs=len(tu.SLEEP_STAGES), n_times=X.shape[-1], sfreq=SFREQ)
    model = tu.train_classifier(model, X[train] / scale, y[train], n_epochs=20, seed=SEED)
    feats = []
    hook = model.final_layer.register_forward_hook(lambda m, inp, out: feats.append(inp[0].flatten(1).cpu()))
    pred = tu.predict_classifier(model, X / scale)
    hook.remove()
    Z = torch.cat(feats).numpy()
    np.savez(path, Z=Z, pred=pred)
    return Z, pred


# --- Metrics ----------------------------------------------------------------

def probe(n_pca=None, C=0.1):
    steps = [StandardScaler()]
    if n_pca is not None:
        steps += [PCA(n_pca, random_state=SEED), StandardScaler()]
    return make_pipeline(*steps, LogisticRegression(C=C, max_iter=1000, class_weight="balanced"))


def n_pca(Z):
    return min(N_PCA, Z.shape[1])


def stage_across(Z, y, subject, pca=False):
    pred = cross_val_predict(probe(n_pca(Z) if pca else None), Z, y, cv=GroupKFold(5).split(Z, y, subject), n_jobs=5)
    return balanced_accuracy_score(y, pred)


def reduce(Z, n=50):
    Z = StandardScaler().fit_transform(Z)
    return PCA(n_components=min(n, Z.shape[1]), random_state=SEED).fit_transform(Z)


def analyse(Z, Z2, y, subject, young, y2, subject2, train_young, test_young):
    """Z: night 1 (all 20 subjects); Z2: night 2 of the subjects that have one."""
    r = {}
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    strata = subject * 10 + y
    n2 = y == N2
    block = np.zeros(len(subject), int)
    for s in np.unique(subject):
        i = np.flatnonzero(subject == s)  # epochs are in time order within a night
        block[i] = np.arange(len(i)) * 5 // len(i)
    both = np.isin(subject, np.unique(subject2))
    for suffix, k in [("", None), (" [PCA]", n_pca(Z))]:
        # 1. subject identification
        pred = cross_val_predict(probe(k), Z, subject, cv=cv.split(Z, strata), n_jobs=5)
        r["subject ID" + suffix] = balanced_accuracy_score(subject, pred)
        pred = cross_val_predict(probe(k), Z, subject, cv=GroupKFold(5).split(Z, subject, block), n_jobs=5)
        r["subject ID (blocks)" + suffix] = balanced_accuracy_score(subject, pred)
        pred = cross_val_predict(probe(k), Z[n2], subject[n2], cv=cv.split(Z[n2], subject[n2]), n_jobs=5)
        r["subject ID (N2)" + suffix] = balanced_accuracy_score(subject[n2], pred)
        # trained on night 1, tested on night 2: the subject is no longer the recording
        p = probe(k).fit(Z[both], subject[both])
        r["subject ID (night 2)" + suffix] = balanced_accuracy_score(subject2, p.predict(Z2))
        p = probe(k).fit(Z[both & n2], subject[both & n2])
        r["subject ID (night 2, N2)" + suffix] = balanced_accuracy_score(subject2[y2 == N2], p.predict(Z2[y2 == N2]))
        # stage, within and across subjects
        pred = cross_val_predict(probe(k), Z, y, cv=cv.split(Z, strata), n_jobs=5)
        r["stage, within subjects" + suffix] = balanced_accuracy_score(y, pred)
        r["stage, across subjects" + suffix] = stage_across(Z, y, subject, pca=k is not None)
    # 3. age group, on unseen subjects
    pred = cross_val_predict(probe(), Z, young, cv=GroupKFold(5).split(Z, young, subject), n_jobs=5)
    r["age group"] = balanced_accuracy_score(young, pred)
    # 5. notebook protocol: trained on 6 young subjects, tested on 4 young and 10 old
    p = probe().fit(Z[train_young], y[train_young])
    r["stage, young test"] = balanced_accuracy_score(y[test_young], p.predict(Z[test_young]))
    r["stage, old"] = balanced_accuracy_score(y[~young], p.predict(Z[~young]))
    # 2. clustering
    P = reduce(Z)
    for k, name in [(20, "k=20"), (5, "k=5")]:
        labels = KMeans(k, n_init=10, random_state=SEED).fit_predict(P)
        r[f"ARI subject ({name})"] = adjusted_rand_score(subject, labels)
        r[f"ARI stage ({name})"] = adjusted_rand_score(y, labels)
        r[f"NMI subject ({name})"] = normalized_mutual_info_score(subject, labels)
        r[f"NMI stage ({name})"] = normalized_mutual_info_score(y, labels)
    labels = KMeans(20, n_init=10, random_state=SEED).fit_predict(P[n2])
    r["ARI subject (N2, k=20)"] = adjusted_rand_score(subject[n2], labels)
    r["NMI subject (N2, k=20)"] = normalized_mutual_info_score(subject[n2], labels)
    r["silhouette subject"] = silhouette_score(P, subject, sample_size=6000, random_state=SEED)
    r["silhouette stage"] = silhouette_score(P, y, sample_size=6000, random_state=SEED)
    r["silhouette subject (N2)"] = silhouette_score(P[n2], subject[n2], sample_size=6000, random_state=SEED)
    return r


# --- Figures ----------------------------------------------------------------

STAGE_COLORS = {"W": "#d8a03a", "N1": "#8fb8a6", "N2": "#3f8f6e", "N3": "#1b3f5e", "REM": "#b5487a"}


def subject_colors(subjects, young_subjects):
    """Young subjects in greens and blues, old subjects in ochres and reds."""
    cool, warm = plt.get_cmap("winter"), plt.get_cmap("autumn")
    ys = [s for s in subjects if s in young_subjects]
    os_ = [s for s in subjects if s not in young_subjects]
    colors = {s: cool(i / max(1, len(ys) - 1) * 0.9) for i, s in enumerate(ys)}
    colors.update({s: warm(i / max(1, len(os_) - 1) * 0.85) for i, s in enumerate(os_)})
    return colors


def tsne_figure(embeddings, y, subject, young, variant):
    rng = np.random.default_rng(SEED)
    idx = np.concatenate([rng.choice(np.flatnonzero(subject == s), 200, replace=False) for s in np.unique(subject)])
    colors = subject_colors(np.unique(subject), set(np.unique(subject[young])))
    fig, axes = plt.subplots(2, len(MODELS), figsize=(11, 3.9))
    for j, name in enumerate(MODELS):
        E = TSNE(perplexity=30, init="pca", random_state=SEED).fit_transform(reduce(embeddings[name][idx]))
        order = rng.permutation(len(idx))
        axes[0, j].scatter(*E[order].T, s=1.5, c=[colors[s] for s in subject[idx][order]], lw=0, rasterized=True)
        axes[1, j].scatter(*E[order].T, s=1.5, c=[STAGE_COLORS[tu.SLEEP_STAGES[k]] for k in y[idx][order]],
                           lw=0, rasterized=True)
        axes[0, j].set_title(name, fontsize=10, color=PRIMARY)
        for ax in axes[:, j]:
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
    axes[0, 0].set_ylabel("by subject", fontsize=9)
    axes[1, 0].set_ylabel("by stage", fontsize=9)
    handles = [plt.Line2D([], [], ls="", marker="o", ms=4, color=c, label=k) for k, c in STAGE_COLORS.items()]
    handles += [plt.Line2D([], [], ls="", marker="o", ms=4, color=plt.get_cmap("winter")(0.4), label="young subjects"),
                plt.Line2D([], [], ls="", marker="o", ms=4, color=plt.get_cmap("autumn")(0.4), label="old subjects")]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    fig.savefig(OUT / f"tsne_{variant}.pdf", dpi=200)
    plt.close(fig)


def bar_figure(df):
    raw = df[df.variant == "raw"].set_index("model").loc[MODELS]
    x = np.arange(len(MODELS))
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.6))
    ax = axes[0]
    for dx, col, color, label in [
        (-0.27, "subject ID", ACCENT, "subject, same night"),
        (0.0, "subject ID (night 2)", "#d9a75c", "subject, other night"),
        (0.27, "stage, across subjects", PRIMARY, "stage, unseen subjects"),
    ]:
        ax.bar(x + dx, raw[col], 0.27, color=color, label=label)
    ax.axhline(1 / 20, color=ACCENT, ls=":", lw=1)
    ax.axhline(1 / 5, color=PRIMARY, ls=":", lw=1)
    ax.set(ylim=(0, 1.15), ylabel="balanced accuracy", title="Linear probe")
    ax.set_xticks(x, MODELS, rotation=20)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=3)
    ax = axes[1]
    ax.bar(x - 0.2, raw["ARI subject (k=20)"], 0.4, color=ACCENT, label="ARI vs subject (k = 20)")
    ax.bar(x + 0.2, raw["ARI stage (k=5)"], 0.4, color=PRIMARY, label="ARI vs stage (k = 5)")
    ax.set(ylabel="adjusted Rand index", title="KMeans, no labels", ylim=(0, 0.42))
    ax.set_xticks(x, MODELS, rotation=20)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "subject_vs_stage.pdf")
    plt.close(fig)


def cmmn_figure(df):
    piv = df.set_index(["model", "variant"])
    x = np.arange(len(MODELS))
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.5))
    for ax, col, title, chance in [
        (axes[0], "subject ID (night 2)", "subject ID, other night", 1 / 20),
        (axes[1], "age group", "young vs old, unseen subjects", 1 / 2),
        (axes[2], "stage, old", "stage on old subjects", 1 / 5),
    ]:
        ax.bar(x - 0.2, [piv.loc[(m, "raw"), col] for m in MODELS], 0.4, color=RULE, label="raw")
        ax.bar(x + 0.2, [piv.loc[(m, "cmmn"), col] for m in MODELS], 0.4, color=PRIMARY, label="after CMMN")
        ax.axhline(chance, color=MUTED, ls=":", lw=1)
        ax.set(ylim=(0, 1), title=title)
        ax.set_xticks(x, MODELS, rotation=30, fontsize=8)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "cmmn_effect.pdf")
    plt.close(fig)


def shift_figure(df):
    raw = df[df.variant == "raw"].set_index("model").loc[MODELS]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.6), sharex=True)
    for ax, col, label in [(axes[0], "gap within - across", "within minus across subjects"),
                           (axes[1], "drop young - old", "young test minus old")]:
        ax.scatter(raw["subject ID (night 2)"], raw[col], color=ACCENT, s=20)
        for m, row in raw.iterrows():
            ax.annotate(m, (row["subject ID (night 2)"], row[col]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        rho = np.corrcoef(raw["subject ID (night 2)"], raw[col])[0, 1]
        ax.set(xlabel="subject ID, other night", title=f"{label}, r = {rho:.2f}")
    axes[0].set_ylabel("loss of stage balanced acc.")
    fig.tight_layout()
    fig.savefig(OUT / "subject_vs_shift.pdf")
    plt.close(fig)


def _tsne(Z, path):
    if path.exists():
        return np.load(path)
    E = TSNE(perplexity=30, init="pca", random_state=SEED).fit_transform(reduce(Z, 50))
    np.save(path, E)
    return E


def _panel(ax, E, colors, rng):
    order = rng.permutation(len(E))
    ax.scatter(*E[order].T, s=1.2, c=np.asarray(colors, dtype=object)[order].tolist(), lw=0, rasterized=True)
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def tsne_maps(embeddings, y, subject, night, variant, per_recording=120, per_subject_n2=200):
    """t-SNE of each model (PCA 50 first, perplexity 30, seed 0), one figure per colouring.

    Main maps: ``per_recording`` random epochs of each night of each subject (both nights).
    N2 map: ``per_subject_n2`` N2 epochs of night 1 of each subject, its own t-SNE.
    """
    rng = np.random.default_rng(SEED)
    rec = subject * 10 + night
    idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(rec == r), per_recording, replace=False)
                                  for r in np.unique(rec)]))
    n2 = np.flatnonzero((night == 1) & (y == N2))
    idx_n2 = np.sort(np.concatenate([rng.choice(n2[subject[n2] == s], min(per_subject_n2, (subject[n2] == s).sum()),
                                                replace=False) for s in np.unique(subject)]))
    young_subjects = set(np.unique(subject[subject < 20]))
    sc = subject_colors(np.unique(subject), young_subjects)
    age_colors = {True: plt.get_cmap("winter")(0.35), False: plt.get_cmap("autumn")(0.2)}
    maps = {m: _tsne(embeddings[m][idx], CACHE / f"tsne2_{m.replace(' ', '_')}_{variant}.npy") for m in MODELS}
    maps_n2 = {m: _tsne(embeddings[m][idx_n2], CACHE / f"tsne2_N2_{m.replace(' ', '_')}_{variant}.npy") for m in MODELS}

    def dot(c, label):
        return plt.Line2D([], [], ls="", marker="o", ms=4, color=c, label=label)

    colorings = {
        "subject": (maps, idx, lambda i: [sc[s] for s in subject[i]],
                    [dot(plt.get_cmap("winter")(0.4), "young subjects (cool colours)"),
                     dot(plt.get_cmap("autumn")(0.4), "old subjects (warm colours)")]),
        "stage": (maps, idx, lambda i: [STAGE_COLORS[tu.SLEEP_STAGES[k]] for k in y[i]],
                  [dot(c, k) for k, c in STAGE_COLORS.items()]),
        "age": (maps, idx, lambda i: [age_colors[s < 20] for s in subject[i]],
                [dot(age_colors[True], "25-34 years"), dot(age_colors[False], "85-101 years")]),
        "N2_subject": (maps_n2, idx_n2, lambda i: [sc[s] for s in subject[i]],
                       [dot(plt.get_cmap("winter")(0.4), "young subjects (cool colours)"),
                        dot(plt.get_cmap("autumn")(0.4), "old subjects (warm colours)")]),
    }
    fig_all, axes_all = plt.subplots(len(colorings), len(MODELS), figsize=(9.5, 1.9 * len(colorings)))
    for row, (key, (mp, ii, colour, handles)) in enumerate(colorings.items()):
        fig, axes = plt.subplots(1, len(MODELS), figsize=(9.5, 2.2))
        for j, m in enumerate(MODELS):
            cols = colour(ii)
            for ax in (axes[j], axes_all[row, j]):
                _panel(ax, mp[m], cols, np.random.default_rng(SEED))
            axes[j].set_title(m, fontsize=10, color=PRIMARY)
            if row == 0:
                axes_all[row, j].set_title(m, fontsize=10, color=PRIMARY)
        axes_all[row, 0].set_ylabel(key.replace("_", " ").replace("N2 subject", "N2 only,\nby subject"), fontsize=9)
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8,
                   bbox_to_anchor=(0.5, -0.08))
        fig.subplots_adjust(wspace=0.05)
        fig.savefig(OUT / f"tsne_{key}_{variant}.pdf", dpi=200)
        plt.close(fig)
    fig_all.subplots_adjust(wspace=0.05, hspace=0.08)
    fig_all.savefig(OUT / f"tsne_overview_{variant}.png", dpi=130, transparent=False, facecolor="white")
    plt.close(fig_all)
    print(f"  t-SNE maps ({variant}) saved", flush=True)


# --- Main -------------------------------------------------------------------

def main():
    seed_everything()
    X_all, y_all, subject_all, night_all = load_data()
    print(X_all.shape, "epochs;", pd.crosstab(subject_all, night_all).shape[0], "subjects;",
          "without night 2:", sorted(set(subject_all) - set(subject_all[night_all == 2])), flush=True)
    first = night_all == 1
    # The split of the notebook, on night 1: 6 young subjects to train, 4 to test
    young_all = subject_all < 20
    iy = np.flatnonzero(first & young_all)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=0).split(
        X_all[iy], y_all[iy], subject_all[iy]))
    train_all = np.zeros(len(y_all), bool)
    train_all[iy[tr]] = True
    print("train subjects", np.unique(subject_all[iy[tr]]), "test subjects", np.unique(subject_all[iy[te]]))

    signals = {"raw": X_all}
    path = CACHE / "X_nights_cmmn.npy"
    if path.exists():
        signals["cmmn"] = np.load(path, mmap_mode="r")
    else:
        recording = subject_all * 10 + night_all  # one filter per night
        reference = np.unique(recording[train_all])
        signals["cmmn"] = tu.cmmn(X_all, recording, reference=reference).astype(np.float32)
        np.save(path, signals["cmmn"])

    # Night-1 indices, used everywhere below
    y, subject, young = y_all[first], subject_all[first], young_all[first]
    y2, subject2 = y_all[~first], subject_all[~first]
    train_young = np.flatnonzero(train_all[first])
    test_young = np.flatnonzero(young & ~train_all[first])

    # Step 1: extraction choices, on the raw signals of night 1
    variants = {v: {m: variants_cached(m, np.asarray(Xv), v) for m in FOUNDATION} for v, Xv in signals.items()}
    rows = []
    for m in FOUNDATION:
        for label, Z in variants["raw"][m].items():
            rows.append({"model": m, "extraction": label, "dim": Z.shape[1],
                         "stage, across subjects": stage_across(Z[first], y, subject),
                         "stage, across subjects [PCA]": stage_across(Z[first], y, subject, pca=True)})
            print(f"  {m} / {label}: {rows[-1]['stage, across subjects']:.3f}", flush=True)
    choices = pd.DataFrame(rows)
    choices.to_csv(OUT / "extraction_choices.csv", index=False, float_format="%.4f")
    chosen = choices.loc[choices.groupby("model")["stage, across subjects"].idxmax()].set_index("model")["extraction"]
    # REVE: its variants are tied (within 0.005); keep the REVE recipe, as in the BCI part of the deck
    chosen["REVE"] = REVE_RECIPE
    print(choices.round(3).to_string(), "\nchosen:", chosen.to_dict(), flush=True)

    embeddings = {}
    for v, Xv in signals.items():
        e = {}
        e["EEGNet"], pred = eegnet_features(np.asarray(Xv), y_all, train_all, v)
        np.save(CACHE / f"eegnet_pred_nights_{v}.npy", pred)
        for m in FOUNDATION:
            e[m] = variants[v][m][chosen[m]]
        embeddings[v] = e
    del signals

    for v in embeddings:
        tsne_maps(embeddings[v], y_all, subject_all, night_all, v)
    if "--metrics" not in sys.argv:  # the probes and clustering, paused for now
        return
    rows = []
    for v in embeddings:
        for m in MODELS:
            start = time.perf_counter()
            Z = embeddings[v][m]
            r = analyse(Z[first], Z[~first], y, subject, young, y2, subject2, train_young, test_young)
            if m == "EEGNet":  # EEGNet's own classifier, as in the notebook
                pred = np.load(CACHE / f"eegnet_pred_nights_{v}.npy")[first]
                r["stage, young test"] = balanced_accuracy_score(y[test_young], pred[test_young])
                r["stage, old"] = balanced_accuracy_score(y[~young], pred[~young])
            rows.append({"model": m, "variant": v, "extraction": chosen.get(m, ""), "dim": Z.shape[1], **r})
            print(f"  {m} ({v}) analysed in {time.perf_counter() - start:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    df["gap within - across"] = df["stage, within subjects"] - df["stage, across subjects"]
    df["drop young - old"] = df["stage, young test"] - df["stage, old"]
    df.to_csv(OUT / "results.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_columns", 50, "display.max_rows", 100):
        print(df.drop(columns="extraction").round(3).set_index(["variant", "model"]).T)
    bar_figure(df)
    cmmn_figure(df)
    shift_figure(df)

if __name__ == "__main__":
    main()
