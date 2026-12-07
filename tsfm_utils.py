"""Data, models and metrics shared by the TSFM notebooks.

Every model has the same interface::

    quantiles = model.predict(context, horizon)

Models load their weights at their first forecast. ``use_cache`` stores the
forecasts and the fine-tunings on disk, so that a second run of a notebook reuses them.

- ``context``: array ``(n_series, n_timesteps)``, NaN for a missing value.
  Models that forecast several variates jointly also take
  ``(n_series, n_variates, n_timesteps)``.
- ``horizon``: number of future timesteps to forecast.
- ``quantiles``: array ``(n_series, [n_variates,] horizon, len(QUANTILES))``.

Models that use covariates also take ``past_covariates``, shaped
``(n_series, n_covariates, n_timesteps)``, known only over the context, and
``future_covariates``, shaped ``(n_series, n_covariates, n_timesteps + horizon)``,
known over the context and the horizon.
"""
import hashlib
import logging
import os
import time
from pathlib import Path

# No progress bar for each download of weights from the Hugging Face Hub (and transformers),
# set before they are imported. Set HF_HUB_DISABLE_PROGRESS_BARS=0 to see them.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import joblib
import numpy as np
import pandas as pd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MEDIAN = QUANTILES.index(0.5)
WEEK = 24 * 7
BIKE_DATA = "data/sebastopol.parquet"  # both directions of one counter, 2020 to 2025
SITES_DATA = "data/bike-counters-2025.parquet"  # every counter, 2024 and 2025
# The 10 busiest streets whose two directions miss under 2% of the hours of 2025; the second direction is the one scored alone
STREETS = [(f"{site} {a}", f"{site} {b}") for site, a, b in [
    ("Totem 73 boulevard de Sébastopol", "N-S", "S-N"), ("Totem 64 Rue de Rivoli", "E-O", "O-E"),
    ("38 rue Turbigo", "NE-SO", "SO-NE"), ("Pont de la Concorde", "N-S", "S-N"),
    ("27 quai de la Tournelle", "NO-SE", "SE-NO"), ("Face au 48 quai de la marne", "NE-SO", "SO-NE"),
    ("36 quai de Grenelle", "NE-SO", "SO-NE"), ("29 boulevard des Batignolles", "E-O", "O-E"),
    ("Quai des Tuileries", "NO-SE", "SE-NO"), ("Totem Cours la Reine", "E-O", "O-E")]]


# --- Data -------------------------------------------------------------------

def load_bike_counts(path=BIKE_DATA):
    """Hourly bike counts in UTC, one column per counter, NaN for a missing hour."""
    df = pd.read_parquet(path)
    counts = df.pivot_table(
        index="date", columns="counter_name", values="bike_count", observed=True
    )
    counts.columns = counts.columns.astype(str)  # categorical columns cannot be joined with older pandas
    return counts.asfreq("h")


LIVE_API = "https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/comptage-velo-donnees-compteurs/exports/csv"


def load_live_counts(counter, days=90):
    """The latest hourly counts of a counter, from the open data of Paris (UTC).

    The city publishes the counts once a day, with about one day of delay.
    """
    from urllib.parse import urlencode

    start = (pd.Timestamp.now("UTC") - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    query = {"select": "date,sum_counts", "where": f'nom_compteur = "{counter}" and date >= "{start}"',
             "order_by": "date", "delimiter": ","}
    raw = pd.read_csv(f"{LIVE_API}?{urlencode(query)}")
    index = pd.to_datetime(raw["date"], utc=True).dt.tz_localize(None)
    return raw.set_index(index)["sum_counts"].astype("float32").asfreq("h")


def load_counter_locations(path=SITES_DATA):
    df = pd.read_parquet(path)
    return df.drop_duplicates("counter_name").set_index("counter_name")[["latitude", "longitude"]]


def load_weather():
    """Hourly weather in Paris in UTC (Open-Meteo, CC BY 4.0)."""
    return pd.read_parquet("data/paris-weather.parquet").set_index("date").asfreq("h")


def french_holidays(start, end):
    from pandas.tseries.holiday import AbstractHolidayCalendar, Easter, EasterMonday, Holiday
    from pandas.tseries.offsets import Day

    class FrenchHolidays(AbstractHolidayCalendar):
        rules = [
            Holiday("New Year", month=1, day=1),
            EasterMonday,
            Holiday("Labour Day", month=5, day=1),
            Holiday("Victory Day", month=5, day=8),
            Holiday("Ascension", month=1, day=1, offset=[Easter(), Day(39)]),
            Holiday("Whit Monday", month=1, day=1, offset=[Easter(), Day(50)]),
            Holiday("Bastille Day", month=7, day=14),
            Holiday("Assumption", month=8, day=15),
            Holiday("All Saints", month=11, day=1),
            Holiday("Armistice", month=11, day=11),
            Holiday("Christmas", month=12, day=25),
        ]

    return FrenchHolidays().holidays(start, end)


# School holidays in Paris (zone C), first and last day off, from data.education.gouv.fr
SCHOOL_HOLIDAYS = [
    ("2019-07-06", "2019-09-01"), ("2019-10-19", "2019-11-03"), ("2019-12-21", "2020-01-05"),
    ("2020-02-08", "2020-02-23"), ("2020-04-04", "2020-04-19"), ("2020-05-20", "2020-05-24"),
    ("2020-07-04", "2020-08-31"), ("2020-10-17", "2020-11-01"), ("2020-12-19", "2021-01-03"),
    ("2021-02-13", "2021-02-28"), ("2021-04-10", "2021-04-25"), ("2021-05-13", "2021-05-16"),
    ("2021-07-06", "2021-09-01"), ("2021-10-23", "2021-11-07"), ("2021-12-18", "2022-01-02"),
    ("2022-02-19", "2022-03-06"), ("2022-04-23", "2022-05-08"), ("2022-05-26", "2022-05-29"),
    ("2022-07-07", "2022-08-31"), ("2022-10-22", "2022-11-06"), ("2022-12-17", "2023-01-02"),
    ("2023-02-18", "2023-03-05"), ("2023-04-22", "2023-05-08"), ("2023-05-18", "2023-05-21"),
    ("2023-07-08", "2023-09-03"), ("2023-10-21", "2023-11-05"), ("2023-12-23", "2024-01-07"),
    ("2024-02-10", "2024-02-25"), ("2024-04-06", "2024-04-21"), ("2024-05-09", "2024-05-12"),
    ("2024-07-06", "2024-09-01"), ("2024-10-19", "2024-11-03"), ("2024-12-21", "2025-01-05"),
    ("2025-02-15", "2025-03-02"), ("2025-04-12", "2025-04-27"), ("2025-05-29", "2025-06-01"),
    ("2025-07-05", "2025-08-31"), ("2025-10-18", "2025-11-02"), ("2025-12-20", "2026-01-04"),
]


def school_holidays(index):
    days = index.normalize()
    return np.any([(days >= start) & (days <= end) for start, end in SCHOOL_HOLIDAYS], axis=0)


def calendar_features(index):
    """Calendar covariates known in advance, in Paris time: hour, day of week, public and school holidays.

    ``index`` is in UTC, like the counts.
    """
    local = index.tz_localize("UTC").tz_convert("Europe/Paris").tz_localize(None)
    holidays = french_holidays(local.min().normalize(), local.max())
    return pd.DataFrame({
        "hour": local.hour,
        "weekday": local.dayofweek,
        "holiday": local.normalize().isin(holidays),
        "school holiday": school_holidays(local),
    }, index=index).astype("float32")


def make_windows(data, origins, context_length, horizon):
    """Cut a (context, future) pair before and after each forecast origin.

    ``data`` is a DataFrame indexed by time. Returns the contexts and futures
    as arrays ``(n_origins, n_columns, n_timesteps)``.
    """
    positions = data.index.get_indexer(origins)
    values = data.to_numpy(dtype="float32").T
    context = np.stack([values[:, p - context_length:p] for p in positions])
    future = np.stack([values[:, p:p + horizon] for p in positions])
    return context, future


def stack_windows(data, origins, context_length, horizon):
    """``make_windows`` with the columns one after the other, as ``(n_columns * n_origins, n_timesteps)``: the first column comes first."""
    context, future = make_windows(data, origins, context_length, horizon)
    return context.transpose(1, 0, 2).reshape(-1, context_length), future.transpose(1, 0, 2).reshape(-1, horizon)


SLEEP_CHANNELS = ["EEG Fpz-Cz", "EEG Pz-Oz"]
SLEEP_STAGES = ["W", "N1", "N2", "N3", "REM"]
# Stages 3 and 4 merged into N3 (AASM); "Sleep stage ?" and movements are dropped
ANNOTATION_TO_STAGE = {
    "Sleep stage W": "W",
    "Sleep stage 1": "N1",
    "Sleep stage 2": "N2",
    "Sleep stage 3": "N3",
    "Sleep stage 4": "N3",
    "Sleep stage R": "REM",
}
SLEEP_EPOCH_SECONDS = 30.0


def load_sleep_data(n_subjects=1, subjects=None):
    """30 s epochs of the first night of the first subjects of Sleep Physionet (Sleep-EDF, 100 Hz).

    ``subjects`` picks other subjects than the first ``n_subjects``: they are sorted
    by age, 0-19 are 25-34 years old, 40-59 are 66-74, 60-77 are 85-101.

    Returns ``X`` ``(n_epochs, 2, 3000)`` in µV, ``y`` the index of the stage
    in ``SLEEP_STAGES``, and ``subject`` the subject of each epoch.
    """
    import mne
    from mne.datasets.sleep_physionet.age import fetch_data

    mne.set_log_level("WARNING")
    files = fetch_data(subjects=list(range(n_subjects) if subjects is None else subjects), recording=[1], on_missing="warn")

    X, y, subject = [], [], []
    for psg_file, hypnogram_file in files:
        raw = mne.io.read_raw_edf(psg_file, include=SLEEP_CHANNELS, preload=True)
        raw.set_annotations(mne.read_annotations(hypnogram_file), emit_warning=False)
        # Keep 30 min of wake before the first and after the last sleep epoch
        sleep = [a for a in raw.annotations
                 if a["description"] not in ("Sleep stage W", "Sleep stage ?", "Movement time")]
        tmin = max(sleep[0]["onset"] - 30 * 60, 0)
        tmax = min(sleep[-1]["onset"] + sleep[-1]["duration"] + 30 * 60, raw.times[-1])
        raw.crop(tmin, tmax)

        events, event_id = mne.events_from_annotations(
            raw, event_id={k: i for i, k in enumerate(ANNOTATION_TO_STAGE)},
            chunk_duration=SLEEP_EPOCH_SECONDS,
        )
        epochs = mne.Epochs(
            raw, events, event_id, tmin=0, tmax=SLEEP_EPOCH_SECONDS - 1 / raw.info["sfreq"],
            baseline=None, preload=True, on_missing="ignore",  # no stage 4 in some nights
        )
        id_to_stage = {v: ANNOTATION_TO_STAGE[k] for k, v in event_id.items()}
        y_night = np.array([SLEEP_STAGES.index(id_to_stage[e]) for e in epochs.events[:, 2]])
        # Files are named SC4ssN..., with ss the subject: robust to a missing subject
        subj = int(Path(psg_file).name[3:5])
        X.append(epochs.get_data(units="uV"))
        y.append(y_night)
        subject.append(np.full(len(y_night), subj))

    return np.concatenate(X), np.concatenate(y), np.concatenate(subject)


def sleep_ages():
    """Age of each subject of Sleep Physionet (Sleep Cassette), ``{subject: age}``, from MNE's table of records."""
    from mne.datasets.sleep_physionet import _utils

    records = pd.read_csv(_utils.AGE_SLEEP_RECORDS)
    return records.groupby("subject").age.first().to_dict()


BNCI_URL = "http://bnci-horizon-2020.eu/database/data-sets/001-2014"
MI_SFREQ = 250
MI_CHANNELS = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2",
    "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz",
]
EOG_CHANNELS = ["EOG1", "EOG2", "EOG3"]
MI_CLASSES = ["left hand", "right hand"]  # feet and tongue are left out


def load_motor_imagery(subjects=range(1, 10), session="T", tmin=2.0, tmax=6.0, eog=False):
    """Left and right hand trials of BCI Competition IV 2a (BNCI 2014-001), 22 channels at 250 Hz.

    Each session of each subject (about 43 MB) is downloaded to ``~/mne_data``,
    in the folder used by MOABB. A trial starts with a fixation cross, the cue
    appears at 2 s and the subject imagines the movement until 6 s. Returns ``X``
    ``(n_trials, 22, n_times)`` in µV, from ``tmin`` to ``tmax`` s after the
    start of the trial, ``y`` the index of the class in ``MI_CLASSES``,
    ``subject``, and the channel names in the 10-10 system. With ``eog=True``,
    the 3 EOG channels are appended to ``X`` and to the names.
    """
    import pooch
    from scipy.io import loadmat

    folder = Path.home() / "mne_data" / "MNE-bnci-data" / "~bci" / "database" / "001-2014"
    n_chans = len(MI_CHANNELS) + (len(EOG_CHANNELS) if eog else 0)
    offsets = np.arange(int(tmin * MI_SFREQ), int(tmax * MI_SFREQ))
    X, y, subject = [], [], []
    for subj in subjects:
        name = f"A{subj:02d}{session}.mat"
        path = pooch.retrieve(f"{BNCI_URL}/{name}", known_hash=None, fname=name, path=folder, progressbar=True)
        # 9 runs: 3 runs of EOG calibration, without trials, then 6 runs of 48 trials
        for run in loadmat(path, struct_as_record=False, squeeze_me=True)["data"]:
            if np.size(run.trial) == 0:
                continue
            keep = run.y <= len(MI_CLASSES)  # classes 1 and 2: left and right hand
            idx = run.trial[keep][:, None] - 1 + offsets  # trial onsets are 1-based
            X.append(run.X[idx, :n_chans].transpose(0, 2, 1).astype(np.float32))
            y.append(run.y[keep].astype(int) - 1)
            subject.append(np.full(keep.sum(), subj))
    ch_names = MI_CHANNELS + (EOG_CHANNELS if eog else [])
    return np.concatenate(X), np.concatenate(y), np.concatenate(subject), ch_names


SIENA_URL = "https://physionet.org/files/siena-scalp-eeg/1.0.0"
SIENA_SFREQ = 200
# Seizure of each recording of patient PN00, in seconds from its start, from
# Seizures-list-PN00.txt (clock times minus the registration start). The list
# gives 19.29.29 as the end of the seizure of PN00-3, one hour after its start:
# we read 18.29.29, a seizure of 60 s like the others.
SIENA_SEIZURES = {
    "PN00-1": (1143, 1213),
    "PN00-2": (1220, 1274),
    "PN00-3": (765, 825),
    "PN00-4": (1006, 1080),
    "PN00-5": (904, 971),
}


def load_siena(recordings=tuple(SIENA_SEIZURES), window_seconds=10):
    """Windows of the recordings of patient PN00 of Siena Scalp EEG (PhysioNet, CC BY 4.0).

    Each recording (about 40 min, 90 MB) is downloaded to ``~/mne_data``, its
    29 EEG channels are resampled from 512 to 200 Hz and cut into windows of
    ``window_seconds``. Returns ``X`` ``(n_windows, 29, n_times)`` in µV (float32),
    ``y`` 1 when the centre of the window is in the seizure, ``recording``, the
    ``start`` of each window in seconds, and the channel names.
    """
    import mne
    import pooch

    mne.set_log_level("WARNING")
    folder = Path.home() / "mne_data" / "siena-scalp-eeg"
    X, y, recording, start = [], [], [], []
    for name in recordings:
        patient = name.split("-")[0]
        path = pooch.retrieve(f"{SIENA_URL}/{patient}/{name}.edf", known_hash=None, fname=f"{name}.edf", path=folder)
        raw = mne.io.read_raw_edf(path, include=r"EEG .*", preload=True)
        raw.rename_channels(lambda ch: ch.removeprefix("EEG "))
        raw.resample(SIENA_SFREQ)
        data = raw.get_data(units="uV").astype(np.float32)
        size = int(window_seconds * SIENA_SFREQ)
        n_windows = data.shape[1] // size
        X.append(data[:, :n_windows * size].reshape(len(raw.ch_names), n_windows, size).transpose(1, 0, 2))
        starts = np.arange(n_windows) * window_seconds
        onset, end = SIENA_SEIZURES[name]
        y.append(((starts + window_seconds / 2 >= onset) & (starts + window_seconds / 2 < end)).astype(int))
        recording.append(np.full(n_windows, name))
        start.append(starts)
    return np.concatenate(X), np.concatenate(y), np.concatenate(recording), np.concatenate(start), raw.ch_names

# --- Metrics ----------------------------------------------------------------

def mase(y_true, quantiles, context, season=WEEK):
    """Mean absolute scaled error of the median, one value per series.

    The error is divided by the error of the seasonal naive forecast
    on the context: below 1, the model beats repeating last week.
    It is undefined (NaN) for a constant context, such as a broken counter.
    """
    scale = np.nanmean(np.abs(context[..., season:] - context[..., :-season]), axis=-1)
    scale = np.where(scale > 0, scale, np.nan)
    error = np.nanmean(np.abs(y_true - quantiles[..., MEDIAN]), axis=-1)
    return error / scale


def wql(y_true, quantiles):
    """Weighted quantile loss, pooled over every series and step: the probabilistic counterpart of the WAPE.

    Pooling keeps a quiet series, whose small total would inflate its own ratio, from dominating the score.
    """
    q = np.array(QUANTILES)
    diff = y_true[..., None] - quantiles
    pinball = np.maximum(q * diff, (q - 1) * diff).mean(axis=-1)
    return 2 * np.nansum(pinball) / np.nansum(np.abs(y_true))


def coverage(y_true, quantiles):
    """Fraction of true values inside the 10-90% interval: 0.8 when calibrated."""
    return np.nanmean((y_true >= quantiles[..., 0]) & (y_true <= quantiles[..., -1]))


def score(y_true, quantiles, context, season=WEEK):
    """MASE averaged over the series, WQL and coverage of the 80% interval pooled over them."""
    return {
        "MASE": np.nanmean(mase(y_true, quantiles, context, season)),
        "WQL": wql(y_true, quantiles),
        "coverage": coverage(y_true, quantiles),
    }


# --- Plots ------------------------------------------------------------------

# The colours of the slides
PRIMARY, ACCENT, MUTED, RULE, PAPER, INK = "#1f6f50", "#a8680f", "#716b5e", "#c4b89a", "#f5f0e4", "#24221d"
# One colour per model, the same in every figure
COLORS = {
    "Seasonal naive": MUTED, "Chronos": "#8fb3a3", "Chronos-Bolt": "#5b8a72", "Chronos-2": PRIMARY,
    "Chronos-3": "#0f4a35", "TimesFM 3": "#4f7f99", "TiRex-2": "#7a5c99", "Timestral": "#d19a4a",
    "t0": ACCENT, "TabICL": "#b5525a",
}


def set_style():
    """Draw figures in the style of the slides: cream background, sans-serif, no top or right spine, as SVG."""
    plt.rcParams.update({
        "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER, "figure.dpi": 110,
        "font.family": "sans-serif", "font.size": 12, "axes.titlesize": 13, "axes.titlelocation": "left",
        "axes.titlecolor": INK, "axes.labelcolor": MUTED, "axes.edgecolor": RULE,
        "axes.spines.top": False, "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED,
        "legend.frameon": False, "legend.labelcolor": INK,
        "axes.prop_cycle": plt.cycler(color=list(COLORS.values())[1:]),
    })
    try:  # the cream page of the slides, in Jupyter and in the HTML export (Colab sandboxes it)
        from IPython.display import HTML, display
        display(HTML(f"<style>body, .jp-Notebook, .jp-NotebookPanel-notebook {{ background: {PAPER}; }}</style>"))
    except ImportError:
        pass
    try:  # vector figures in the notebook, sharp on the slides and in the HTML export
        from matplotlib_inline.backend_inline import set_matplotlib_formats
        set_matplotlib_formats("svg")
    except ImportError:
        pass


def model_color(label):
    """Colour of the model a label starts with: "t0 + calendar" is drawn in the colour of t0."""
    return next((c for name, c in sorted(COLORS.items(), key=lambda x: -len(x[0])) if label.startswith(name)), ACCENT)


def table(df, digits=3, best=("MASE", "WQL")):
    """Format a table of scores, the lowest error of each column in bold (every column if none is named in `best`)."""
    columns = [c for c in df.columns if c in best] or list(df.columns)
    return df.style.format(f"{{:.{digits}f}}").highlight_min(subset=columns, props=f"font-weight: bold; color: {PRIMARY}")


def plot_forecast(index, context, future, quantiles, ax=None, label="forecast", n_context=WEEK):
    """Plot the end of the context, the truth, and the median forecast with its 10-90% band."""
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 3))
    horizon = len(future)
    past, ahead = index[-horizon - n_context:-horizon], index[-horizon:]
    color = model_color(label)
    ax.plot(past, context[-n_context:], color=PRIMARY, lw=1.2)
    ax.plot(ahead, future, color=INK, lw=1, ls=":", label="truth")
    ax.plot(ahead, quantiles[:, MEDIAN], color=color, lw=1.8, label=label)
    ax.fill_between(ahead, quantiles[:, 0], quantiles[:, -1], color=color, alpha=0.25, lw=0)
    ax.axvline(ahead[0], color=RULE, lw=1)
    locator = mdates.AutoDateLocator()
    ax.xaxis.set(major_locator=locator, major_formatter=mdates.ConciseDateFormatter(locator))
    ax.legend(loc="upper left")
    return ax


def plot_hypnogram(stages, ax=None, epoch_seconds=SLEEP_EPOCH_SECONDS, **kwargs):
    """Plot a night of sleep stages (indices in ``SLEEP_STAGES``), deepest sleep at the bottom."""
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 2.5))
    # Clinical order, top to bottom: W, REM, N1, N2, N3
    order = ["W", "REM", "N1", "N2", "N3"]
    level = np.array([order.index(SLEEP_STAGES[s]) for s in stages])
    hours = np.arange(len(stages)) * epoch_seconds / 3600
    ax.step(hours, level, where="post", **kwargs)
    ax.set_yticks(range(len(order)), order)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlabel("Time (hours)")
    return ax


# --- EEG models -------------------------------------------------------------

EEG_BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}


def band_power(X, sfreq, bands=EEG_BANDS):
    """Log power of each channel in each frequency band, ``(n, n_chans * n_bands)``.

    The classic hand-made features of EEG, and a baseline for any model.
    """
    from scipy.signal import welch

    freqs, psd = welch(X, fs=sfreq, nperseg=min(X.shape[-1], int(2 * sfreq)), axis=-1)
    power = [psd[..., (freqs >= low) & (freqs < high)].mean(-1) for low, high in bands.values()]
    return np.log(np.stack(power, axis=-1)).reshape(len(X), -1)


def cmmn(X, domain, reference, filter_size=128):
    """Convolutional Monge Mapping Normalization (Gnassounou et al., NeurIPS 2023).

    Filters the signals of each domain (a subject, a recording) so that the power
    spectrum of each channel matches a barycentre of the spectra of the
    ``reference`` domains. A new domain needs only its own unlabelled signals.

    X : ``(n, n_chans, n_times)``; domain : ``(n,)``; reference : the domains
    whose barycentre is the target, usually the training ones.
    """
    from scipy.signal import fftconvolve, welch

    psd = {d: welch(X[domain == d], nperseg=filter_size, axis=-1)[1].mean(0) for d in np.unique(domain)}
    barycentre = np.mean([np.sqrt(psd[d]) for d in np.unique(reference)], axis=0) ** 2
    X_mapped = np.empty_like(X)
    for d, p in psd.items():
        # Filter whose Fourier transform is sqrt(barycentre / psd), centred in time
        h = np.fft.fftshift(np.fft.irfft(np.sqrt(barycentre / p), n=filter_size, axis=-1), axes=-1)
        X_mapped[domain == d] = fftconvolve(X[domain == d], h[None], mode="same", axes=-1)
    return X_mapped


def train_classifier(model, X, y, n_epochs=10, batch_size=64, lr=1e-3, seed=0, n_classes=None):
    """Train a torch classifier on ``X`` ``(n, n_chans, n_times)`` with a class-weighted loss.

    ``n_classes`` defaults to ``y.max() + 1``: give it when a class may be missing from ``y``.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X, y = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y)
    counts = torch.bincount(y, minlength=n_classes or 0).float().clamp(min=1)
    loss_fn = torch.nn.CrossEntropyLoss(weight=(len(y) / (len(counts) * counts)).to(DEVICE))
    params = model.parameter_groups(lr) if hasattr(model, "parameter_groups") else model.parameters()
    optimizer = torch.optim.AdamW(params, lr=lr)
    model.to(DEVICE).train()
    # NNPACK, the default CPU convolution of some builds, is 10 times slower on EEGNet.
    # Deterministic convolutions on the GPU, so that a second run gives the same model.
    with torch.backends.nnpack.flags(enabled=False), \
            torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True):
        for _ in range(n_epochs):
            for batch in np.array_split(rng.permutation(len(y)), max(1, len(y) // batch_size)):
                optimizer.zero_grad()
                loss = loss_fn(model(X[batch].to(DEVICE)), y[batch].to(DEVICE))
                loss.backward()
                optimizer.step()
    return model.eval()


@torch.no_grad()
def predict_classifier(model, X, batch_size=512):
    X = torch.as_tensor(X, dtype=torch.float32)
    with torch.backends.nnpack.flags(enabled=False):
        logits = [model(X[i:i + batch_size].to(DEVICE)).cpu() for i in range(0, len(X), batch_size)]
    return torch.cat(logits).argmax(1).numpy()


def euclidean_alignment(X, groups, reg=1e-6):
    """Euclidean alignment (He and Wu, 2019) of ``X`` ``(n, n_chans, n_times)``, one group at a time.

    The trials of each group (a subject, a session) are whitened by their mean spatial
    covariance, so that every group has the identity as mean covariance. It needs no
    label, so it also applies to a test subject. The aligned signals are multiplied by
    the overall standard deviation of ``X``, to stay in µV-like units for the models
    that expect µV.
    """
    X = np.asarray(X, dtype=np.float32)
    out = np.empty_like(X)
    for g in np.unique(groups):
        m = groups == g
        R = np.einsum("nct,ndt->cd", X[m], X[m]) / (m.sum() * X.shape[-1])
        R = R + reg * np.trace(R) / len(R) * np.eye(len(R))
        w, V = np.linalg.eigh(R)
        out[m] = np.einsum("cd,ndt->nct", (V / np.sqrt(w)) @ V.T, X[m])
    return out * X.std()


def logistic_path(X_train, y_train, X_evals, Cs=(1e-3, 1e-2, 1e-1, 1.0), max_iter=300):
    """Logistic regressions on standardised features, one per ``C``, on ``DEVICE``.

    The same objective as scikit-learn's ``LogisticRegression(C=C)`` after a ``StandardScaler``,
    fit with L-BFGS in torch, from the strongest to the weakest regularisation, each fit
    starting from the previous one. Much faster than scikit-learn for many fits on thousands
    of features, as when probing every block. Returns ``preds[i][j]``, the predicted classes
    of ``X_evals[j]`` with ``Cs[i]``.
    """
    X = torch.as_tensor(np.asarray(X_train, dtype=np.float32), device=DEVICE)
    mean, std = X.mean(0), X.std(0) + 1e-6
    X = (X - mean) / std
    evals = [(torch.as_tensor(np.asarray(E, dtype=np.float32), device=DEVICE) - mean) / std for E in X_evals]
    y = torch.as_tensor(np.asarray(y_train), device=DEVICE)
    n, n_classes = len(y), int(y.max()) + 1
    W = torch.zeros(X.shape[1], n_classes, device=DEVICE, requires_grad=True)
    b = torch.zeros(n_classes, device=DEVICE, requires_grad=True)
    preds = []
    for C in Cs:
        # sklearn's loss divided by C n; with two classes, sklearn has a single weight vector
        penalty = (2 if n_classes == 2 else 1) / (C * n)
        opt = torch.optim.LBFGS([W, b], max_iter=max_iter, tolerance_grad=1e-7, tolerance_change=1e-10,
                                history_size=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(X @ W + b, y) + 0.5 * penalty * (W ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            preds.append([(E @ W + b).argmax(1).cpu().numpy() for E in evals])
    return preds


def _to_200(X, sfreq):
    """Resample ``X`` to 200 Hz, the sampling rate of the EEG foundation models."""
    from math import gcd

    from scipy.signal import resample_poly

    if sfreq == 200:
        return np.asarray(X, dtype=np.float32)
    g = gcd(200, int(sfreq))
    return resample_poly(X, 200 // g, int(sfreq) // g, axis=-1).astype(np.float32)


def _readout(tokens, per_channel):
    """``tokens`` ``(n, [n_blocks,] n_chans, dim)``: flattened per electrode, or averaged over them."""
    return tokens.reshape(*tokens.shape[:-2], -1) if per_channel else tokens.mean(-2)


@torch.no_grad()
def _electrode_tokens(forward, X, ch_names, single_channel, layers, batch_size):
    """Run ``forward(x, ch_names)`` on batches of ``X``, and stack its outputs.

    ``forward`` returns the tokens of each electrode averaged over time, ``(b, c, dim)``, or
    with ``layers`` those of every block, ``(b, n_blocks + 1, c, dim)``. With ``single_channel``,
    each electrode goes through the model alone, and its tokens are put back in place.
    """
    X = torch.as_tensor(X, dtype=torch.float32)
    groups = [[i] for i in range(X.shape[1])] if single_channel else [list(range(X.shape[1]))]
    out = []
    for i in range(0, len(X), batch_size):
        x = X[i:i + batch_size].to(DEVICE)
        parts = [forward(x[:, idx], [ch_names[j] for j in idx] if ch_names else None) for idx in groups]
        tokens = torch.cat(parts, dim=-2).float().cpu()
        out.append(tokens.half() if layers else tokens)  # every block: float16, to save memory
    return torch.cat(out).numpy()


def _block_outputs(blocks, run):
    """Run ``run()`` and collect the input of the first block and the output of every block."""
    outs = []
    hooks = [b.register_forward_hook(lambda m, i, o: outs.append(o)) for b in blocks]
    hooks.append(blocks[0].register_forward_pre_hook(lambda m, i: outs.insert(0, i[0])))
    try:
        run()
    finally:
        for h in hooks:
            h.remove()
    return outs


EMBED_OPTIONS = """
    ``per_channel=False``: the tokens of each electrode, averaged over time, are kept apart
    and flattened, ``(n, n_chans * dim)``, instead of averaged over the electrodes too, ``(n, dim)``.
    ``single_channel=True``: each electrode goes through the model alone, with its own name,
    after the same scaling as the whole epoch (no attention across electrodes); implies ``per_channel``.
    ``layers=True``: the features after every transformer block, ``(n, n_blocks + 1, ...)`` in float16,
    index 0 being the input of the first block (the patch and position embeddings).
"""


def labram_embed(X, sfreq, ch_names, window_seconds=10, per_channel=False, single_channel=False,
                 layers=False, batch_size=256):
    """Frozen LaBraM features of each epoch of ``X`` ``(n, n_chans, n_times)``, in µV.

    LaBraM expects 200 Hz, signals in units of 100 µV, and at most 16 patches
    of 1 s per channel. Each epoch is cut into windows of ``window_seconds``
    (whole seconds, at most the epoch), and the features of its windows are averaged.
    The features are the mean of the output tokens, 200 numbers.
    """
    from braindecode.models import Labram

    model = Labram.from_pretrained("braindecode/labram-pretrained").to(DEVICE).eval()
    X = _to_200(X, sfreq) / 100
    n, n_chans, n_times = X.shape
    size = min(window_seconds, n_times // 200) * 200
    n_windows = n_times // size
    windows = X[..., :n_windows * size].reshape(n, n_chans, n_windows, size).transpose(0, 2, 1, 3)

    def forward(x, chs):
        run = lambda: model(x, ch_names=chs, return_features=True)  # noqa: E731
        if not layers:
            return run()["tokens"].mean(2)
        # The class token first, then the patches of each electrode
        outs = _block_outputs(model.blocks, run)
        return torch.stack([o[:, 1:].unflatten(1, [x.shape[1], -1]).mean(2) for o in outs], 1)

    tokens = _electrode_tokens(forward, windows.reshape(n * n_windows, n_chans, size), list(ch_names),
                               single_channel, layers, batch_size)
    tokens = tokens.reshape(n, n_windows, *tokens.shape[1:]).mean(1, dtype=np.float32)
    return _readout(tokens.astype(np.float16) if layers else tokens, per_channel or single_channel)


def cbramod_embed(X, sfreq, per_channel=False, single_channel=False, layers=False, batch_size=64):
    """Frozen CBraMod features of each epoch of ``X`` ``(n, n_chans, n_times)``, in µV.

    CBraMod expects 200 Hz and signals in units of 100 µV, as in its pretraining
    on TUEG (30 s segments). It cuts each channel into patches of 1 s, and its
    positional encoding is a convolution over the channels and the patches: it
    takes no electrode names. The features are the mean of the output tokens
    over the channels and the patches, 200 numbers.
    """
    from braindecode.models import CBraMod

    X = _to_200(X, sfreq) / 100
    X = X[..., :X.shape[-1] // 200 * 200]
    model = CBraMod.from_pretrained("braindecode/cbramod-pretrained").to(DEVICE).eval()

    def forward(x, chs):
        run = lambda: model(x, return_features=True)  # noqa: E731
        if not layers:
            return run()["features"].mean(2)
        return torch.stack([o.mean(2) for o in _block_outputs(model.encoder.layers, run)], 1)

    tokens = _electrode_tokens(forward, X, None, single_channel, layers, batch_size)
    return _readout(tokens, per_channel or single_channel)


def reve_embed(X, sfreq, ch_names, per_channel=False, single_channel=False, layers=False, batch_size=64):
    """Frozen REVE-Base features of each epoch of ``X`` ``(n, n_chans, n_times)``.

    REVE expects 200 Hz, and each epoch z-scored over its channels and time together,
    then clipped at 15 standard deviations, as in its pretraining: the absolute
    amplitude is lost, the relative amplitude of the electrodes is kept. It places the
    electrodes from their names (3D positions), and takes the whole epoch at once.
    The features are the mean of the output tokens, 512 numbers.
    Weights under the REVE Responsible Use License.
    """
    from braindecode.models import REVE

    X = _to_200(X, sfreq)
    X = (X - X.mean((1, 2), keepdims=True)) / (X.std((1, 2), keepdims=True) + 1e-8)
    X = np.clip(X, -15, 15)
    model = REVE.from_pretrained(
        "brain-bzh/reve-base", n_outputs=2, n_times=X.shape[-1], sfreq=200,
        chs_info=[{"ch_name": c} for c in ch_names], on_non_divisible="pad",
    ).to(DEVICE).eval()

    def forward(x, chs):
        pos = model.get_positions(chs).to(DEVICE)[None].expand(len(x), -1, -1)
        if not layers:
            return model(x, pos=pos, return_features=True)["features"].mean(2)
        outs = model(x, pos=pos, return_output=True)  # the input of the first block, then every block
        return torch.stack([o.unflatten(1, [x.shape[1], -1]).mean(2) for o in outs], 1)

    tokens = _electrode_tokens(forward, X, list(ch_names), single_channel, layers, batch_size)
    return _readout(tokens, per_channel or single_channel)


for _embed in (labram_embed, cbramod_embed, reve_embed):
    _embed.__doc__ += EMBED_OPTIONS


@torch.no_grad()
def mantis_embed(X, n_times=512, layers=False, batch_size=256):
    """Frozen MantisV2 features of each epoch of ``X`` ``(n, n_chans, n_times)``.

    Mantis is univariate and takes series of 512 points: each channel is
    resampled to ``n_times`` points and embedded on its own, and the features of
    the channels are concatenated. As advised for zero-shot features, we read
    the 3rd transformer layer, its class token and mean token together.
    With ``layers=True``, the same features after every one of its 6 blocks,
    ``(n, 7, n_chans * 512)`` in float16, index 0 being the input of the first block.
    """
    from mantis.architecture import MantisV2
    from mantis.trainer import MantisTrainer
    from scipy.signal import resample

    X = resample(X, n_times, axis=-1).astype(np.float32)
    if not layers:
        network = MantisV2(device=DEVICE, return_transf_layer=2, output_token="combined")
        network = network.from_pretrained("paris-noah/MantisV2")
        return MantisTrainer(device=DEVICE, network=network).transform(X, batch_size=batch_size)

    network = MantisV2(device=DEVICE, return_transf_layer=-1, output_token="combined")
    network = network.from_pretrained("paris-noah/MantisV2").to(DEVICE).eval()
    transformer = network.transf_unit

    def forward(x, chs):
        n, n_chans, t = x.shape
        z = network.tokgen_unit(x.reshape(n * n_chans, 1, t))
        h = torch.cat([z, transformer.cls_token[None, None].expand(len(z), 1, -1)], 1)[:, None]
        outs = [h]
        for block in transformer.transformer.layers:
            h = block(h)
            outs.append(h)
        # "combined": the class token (last) and the mean of the other tokens
        return torch.stack([torch.cat([o[:, 0, -1], o[:, 0, :-1].mean(1)], 1).reshape(n, n_chans, -1)
                            for o in outs], 1)

    return _readout(_electrode_tokens(forward, X, None, False, True, batch_size), per_channel=True)


class FineTuned(torch.nn.Module):
    """A pretrained encoder and a linear head, trained together on the task (fine-tuning).

    ``name`` is "LaBraM", "CBraMod", "REVE" or "Mantis". The inputs are adapted
    as for the linear probes (``labram_embed``, ``cbramod_embed``, ``reve_embed``,
    ``mantis_embed``) by ``prepare``, in numpy, once, before training::

        model = FineTuned("CBraMod", n_outputs=5, sfreq=100, ch_names=["Fpz", "Pz"])
        model = train_classifier(model, model.prepare(X_train), y_train, lr=1e-4)
        y_pred = predict_classifier(model, model.prepare(X_test))

    The features are pooled as for the probes, except for CBraMod, whose channels are kept
    apart (``cbramod_embed(..., per_channel=True)``), as in its paper.
    ``train_classifier`` gives the head a learning rate 10 times larger than the encoder.
    """

    def __init__(self, name, n_outputs, sfreq, ch_names, n_times=None, seed=0):
        super().__init__()
        torch.manual_seed(seed)  # the initialisation of the head
        from braindecode.models import CBraMod, Labram, REVE

        self.name, self.sfreq, self.ch_names = name, sfreq, list(ch_names)
        if name == "LaBraM":
            self.encoder = Labram.from_pretrained("braindecode/labram-pretrained")
            dim = 200
        elif name == "CBraMod":
            self.encoder = CBraMod.from_pretrained("braindecode/cbramod-pretrained")
            dim = 200 * len(ch_names)
        elif name == "REVE":
            self.encoder = REVE.from_pretrained(
                "brain-bzh/reve-base", n_outputs=n_outputs, n_times=self._n_times_200(n_times), sfreq=200,
                chs_info=[{"ch_name": c} for c in ch_names], on_non_divisible="pad",
            )
            dim = 512
        elif name == "Mantis":
            from mantis.architecture import MantisV2

            self.encoder = MantisV2(device=DEVICE, return_transf_layer=2, output_token="combined")
            self.encoder = self.encoder.from_pretrained("paris-noah/MantisV2")
            dim = 512 * len(ch_names)
        else:
            raise ValueError(f"unknown model {name!r}")
        self.head = torch.nn.Linear(dim, n_outputs)

    def _n_times_200(self, n_times):
        return None if n_times is None else int(round(n_times * 200 / self.sfreq))

    def prepare(self, X):
        """Resample and scale ``X`` ``(n, n_chans, n_times)`` in µV, as in pretraining."""
        from math import gcd

        from scipy.signal import resample, resample_poly

        if self.name == "Mantis":
            return resample(X, 512, axis=-1).astype(np.float32)
        g = gcd(200, int(self.sfreq))
        X = resample_poly(X, 200 // g, int(self.sfreq) // g, axis=-1)
        if self.name == "REVE":  # z-scored over the channels and time together, as in reve_embed
            X = (X - X.mean((1, 2), keepdims=True)) / (X.std((1, 2), keepdims=True) + 1e-8)
            return np.clip(X, -15, 15).astype(np.float32)
        return (X[..., :X.shape[-1] // 200 * 200] / 100).astype(np.float32)

    def features(self, x):
        if self.name == "LaBraM":
            # at most 16 patches of 1 s: windows of 10 s at most, their features averaged
            n, n_chans, n_times = x.shape
            size = min(10, n_times // 200) * 200
            n_windows = n_times // size
            w = x[..., :n_windows * size].reshape(n, n_chans, n_windows, size).transpose(1, 2)
            w = w.reshape(n * n_windows, n_chans, size)
            out = self.encoder(w, ch_names=self.ch_names, return_features=True)["embedding"]
            return out.reshape(n, n_windows, -1).mean(1)
        if self.name == "CBraMod":
            # mean over the patches only: the features of each channel are kept apart
            return self.encoder(x, return_features=True)["features"].mean(2).flatten(1)
        if self.name == "REVE":
            return self.encoder(x, return_features=True)["embedding"]
        # Mantis: each channel on its own, the features of the channels concatenated
        n, n_chans, n_times = x.shape
        return self.encoder(x.reshape(n * n_chans, 1, n_times)).reshape(n, -1)

    def forward(self, x):
        return self.head(self.features(x))

    def parameter_groups(self, lr):
        return [{"params": self.encoder.parameters(), "lr": lr}, {"params": self.head.parameters(), "lr": 10 * lr}]


def fine_tune(name, X_train, y_train, X_test, sfreq, ch_names, n_outputs, n_epochs=3, lr=1e-4):
    """Fine-tune ``FineTuned(name)`` on the train set, and predict the test set.

    Returns the predicted classes of ``X_test`` and the seconds that the training and the
    prediction took. Goes through the cache of ``use_cache``: a second run reads the
    predictions from disk, and reports the time of the first run.
    """
    return _memory.cache(_fine_tune)(name, X_train, y_train, X_test, sfreq, list(ch_names), n_outputs, n_epochs, lr)


def _fine_tune(name, X_train, y_train, X_test, sfreq, ch_names, n_outputs, n_epochs, lr):
    start = time.perf_counter()
    model = FineTuned(name, n_outputs=n_outputs, sfreq=sfreq, ch_names=ch_names, n_times=X_train.shape[-1])
    model = train_classifier(model, model.prepare(X_train), y_train, n_epochs=n_epochs, lr=lr)
    y_pred = predict_classifier(model, model.prepare(X_test), batch_size=64)
    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return y_pred, time.perf_counter() - start


# --- Models -----------------------------------------------------------------

_memory = joblib.Memory(None, verbose=0)


def use_cache(location=".cache"):
    """Store the forecasts and the fine-tunings on disk, so that the next run reuses them.

    Editing the model code of this file clears the cache, editing the plots or the data loaders does not.
    Delete the folder to recompute them, or pass ``location=None`` to turn the cache off.
    """
    global _memory
    _memory = joblib.Memory(location, verbose=0)
    source = Path(__file__).read_text()
    models = source[source.index("# --- EEG models"):]  # the code a cached forecast or fine-tuning depends on
    _memory.cache(_clear_cache)(hashlib.sha256(models.encode()).hexdigest())


def _clear_cache(file_hash):
    # Only runs for a new hash
    _memory.cache(_forecast).clear(warn=False)
    _memory.cache(_fine_tune).clear(warn=False)


def _forecast(name, settings, model, context, horizon, kwargs):
    # The compute time is cached with the forecast, so that a replayed run reports the real cost
    start = time.perf_counter()
    if not model.loaded:
        model.load()
        model.loaded = True
    return model.forecast(context, horizon, **kwargs), time.perf_counter() - start


def predict_in_chunks(model, context, horizon, size=8, **kwargs):
    """Forecast ``size`` series at a time, to bound the memory of long contexts.

    The arguments with one entry per series, such as covariates, are cut the same way.
    """
    quantiles = []
    for start in range(0, len(context), size):
        part = {k: v if isinstance(v, str) else v[start:start + size] for k, v in kwargs.items()}
        quantiles.append(model.predict(context[start:start + size], horizon, **part))
    return np.concatenate(quantiles)


class Forecaster:
    """The common interface. ``predict`` loads the weights at the first forecast
    and goes through the cache of ``use_cache``.

    Each model defines ``load``, which loads its weights, and ``forecast``, the
    native call of its library. After a forecast, ``seconds`` holds the time it took to compute,
    also when it comes from the cache.
    """

    name = ""
    loaded = False

    def load(self):
        pass

    def predict(self, context, horizon, **kwargs):
        settings = {k: v for k, v in vars(self).items() if k not in ("loaded", "seconds") and isinstance(v, (int, float, str))}
        quantiles, self.seconds = _memory.cache(_forecast, ignore=["model"])(self.name, settings, self, context, horizon, kwargs)
        return quantiles


class SeasonalNaive(Forecaster):
    """Repeat the last week. No uncertainty: every quantile is the same."""

    name = "Seasonal naive"

    def forecast(self, context, horizon):
        last_week = context[..., -WEEK:]
        forecast = np.concatenate([last_week] * (horizon // WEEK + 1), axis=-1)[..., :horizon]
        return np.repeat(forecast[..., None], len(QUANTILES), axis=-1)


class Chronos(Forecaster):
    """Chronos (Amazon, 2024): T5 encoder-decoder over quantized values.

    Each value is scaled and binned into one of 4096 tokens, then the decoder
    samples the future one token at a time, like a language model.
    """

    name = "Chronos"

    def __init__(self, checkpoint="amazon/chronos-t5-small"):
        self.checkpoint = checkpoint

    def load(self):
        import chronos.chronos
        from chronos import BaseChronosPipeline

        # Chronos warns at every call with a horizon above 64 steps
        logging.getLogger(chronos.chronos.__file__).setLevel(logging.ERROR)
        self.pipeline = BaseChronosPipeline.from_pretrained(self.checkpoint, device_map=DEVICE)

    def forecast(self, context, horizon, chunk_size=4):
        # Small chunks of series bound the memory of the sampled paths
        quantiles = [
            self.pipeline.predict_quantiles(
                torch.tensor(chunk), prediction_length=horizon, quantile_levels=QUANTILES
            )[0]
            for chunk in np.split(context, range(chunk_size, len(context), chunk_size))
        ]
        return torch.cat(quantiles).numpy()


class ChronosBolt(Chronos):
    """Chronos-Bolt (Amazon, 2024): T5 encoder-decoder over patches of 16 steps.

    The decoder outputs the quantiles of the next 64 steps at once.
    """

    name = "Chronos-Bolt"

    def __init__(self, checkpoint="amazon/chronos-bolt-small"):
        super().__init__(checkpoint)


class Chronos2(Forecaster):
    """Chronos-2 (Amazon, 2025): encoder-only over patches of 16 steps.

    Its group attention mixes the variates and covariates of a series, or
    several series when ``cross_learning=True``.
    """

    name = "Chronos-2"

    def load(self):
        from chronos import Chronos2Pipeline

        self.pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=DEVICE)

    def forecast(self, context, horizon, past_covariates=None, future_covariates=None,
                 cross_learning=False):
        inputs = [{"target": target, "past_covariates": {}, "future_covariates": {}} for target in context]
        for name, covariates in [("past", past_covariates), ("future", future_covariates)]:
            for row, values in zip(inputs, covariates if covariates is not None else []):
                for i, v in enumerate(values):
                    row["past_covariates"][f"{name}{i}"] = v[:context.shape[-1]]
                    if name == "future":
                        row["future_covariates"][f"{name}{i}"] = v[context.shape[-1]:]
        quantiles, _ = self.pipeline.predict_quantiles(
            inputs, prediction_length=horizon, quantile_levels=QUANTILES,
            cross_learning=cross_learning,
        )
        # Chronos-2 keeps a variate axis, which univariate inputs do not have.
        return torch.stack(quantiles).squeeze(1).numpy()


class Chronos3(Chronos2):
    """Chronos-3 (Amazon, 2026): encoder-only over patches of 16 steps, context up to 32768.

    Same inputs as Chronos-2. Its library learns across the series of a batch by default:
    the wrapper turns it off, since a batch of forecast origins would leak the future.
    """

    name = "Chronos-3"

    def __init__(self, checkpoint="amazon/chronos-3-small"):
        self.checkpoint = checkpoint

    def load(self):
        from chronos import Chronos3Pipeline

        self.pipeline = Chronos3Pipeline.from_pretrained(self.checkpoint, device_map=DEVICE)


class TimesFM3(Forecaster):
    """TimesFM 3 (Google, 2026): decoder-only over patches of 32 steps.

    Attention alternates over time and across variates, so it takes covariates.
    The whole horizon is predicted in one pass, from masked future patches.
    """

    name = "TimesFM 3"

    def load(self):
        from timesfm3 import TimesFM3Forecaster

        self.model = TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch", device=DEVICE)

    def forecast(self, context, horizon, past_covariates=None, future_covariates=None):
        n_series = len(context)
        out = self.model.predict_batch(
            contexts=list(context), horizon=horizon, return_quantiles=True, make_positive=True,
            past_only_covariates=None if past_covariates is None else list(past_covariates),
            past_future_covariates=None if future_covariates is None else list(future_covariates),
        )
        # Deciles 0.1 to 0.9, as QUANTILES
        return np.stack([o.quantiles for o in out]).reshape(n_series, *np.shape(context)[1:-1], horizon, -1)


class TiRex2(Forecaster):
    """TiRex-2 (NX-AI, 2026): xLSTM, a recurrent network, over patches of 32 steps.

    The recurrent state carries the context and masked future patches, with
    variates and covariates. It keeps the last 2048 steps and forecasts at
    most 320.
    """

    name = "TiRex-2"

    def load(self):
        from tirex2 import load_model

        self.model = load_model("NX-AI/TiRex-2", device=DEVICE)

    def forecast(self, context, horizon, past_covariates=None, future_covariates=None):
        from tirex2 import TimeseriesType

        univariate = context.ndim == 2
        targets = context[:, None] if univariate else context
        series = [TimeseriesType(
            target=torch.tensor(targets[i]),
            past_covariates=None if past_covariates is None else torch.tensor(past_covariates[i]),
            future_covariates=None if future_covariates is None else torch.tensor(future_covariates[i]),
        ) for i in range(len(context))]
        # Each forecast is (variates, quantiles, horizon)
        quantiles = np.stack(self.model.forecast(series, prediction_length=horizon, output_type="numpy"))
        quantiles = quantiles.transpose(0, 1, 3, 2)
        return quantiles[:, 0] if univariate else quantiles


class Timestral(Forecaster):
    """Timestral (Mistral, 2026): causal transformer over patches of 32 steps.

    Learned forecast tokens read the context, up to 32768 steps, and give
    1024 steps at once. Layers alternate attention over time and over the
    variates and covariates.
    """

    name = "Timestral"

    def __init__(self, checkpoint="mistralai/Timestral-209M"):
        self.checkpoint = checkpoint

    def load(self):
        from timestral import TimestralForecaster

        self.model = TimestralForecaster.from_pretrained(self.checkpoint, device=DEVICE)

    def forecast(self, context, horizon, past_covariates=None, future_covariates=None):
        with torch.no_grad():
            forecast = self.model.forecast(
                context, prediction_length=horizon,
                past_covariates=past_covariates, known_covariates=future_covariates,
            )
        quantiles = torch.stack([forecast.quantile(q) for q in QUANTILES], dim=-1).float().cpu().numpy()
        # Timestral keeps a variate axis, which univariate inputs do not have.
        return quantiles[:, 0] if context.ndim == 2 else quantiles


class T0(Forecaster):
    """t0 (The Forecasting Company, 2026): decoder over patches of 32 steps.

    Its layers alternate attention over time and over the variates, so it takes
    multivariate inputs and covariates, and decodes up to 1024 steps at once.
    """

    name = "t0"

    def __init__(self, checkpoint="theforecastingcompany/t0-gamma"):
        self.checkpoint = checkpoint

    def load(self):
        from t0 import T0Forecaster

        self.model = T0Forecaster.from_pretrained(self.checkpoint).to(DEVICE).eval()

    def forecast(self, context, horizon, past_covariates=None, future_covariates=None):
        if past_covariates is not None:
            # Past-only covariates are extra variates, forecast with the target.
            context = np.concatenate([context[:, None], past_covariates], axis=1)
        with torch.no_grad():
            out = self.model.predict(
                context, horizon=horizon, quantile_levels=QUANTILES,
                future_covariates=future_covariates,
                trim_leading_missing=True, clip_nonnegative=True,
            )
        quantiles = out.quantiles.float().cpu().numpy()
        return quantiles if past_covariates is None else quantiles[:, 0]


def _tabicl_load_once():
    """Patch TabICL, which fits one regressor per series and reloads the checkpoint for each, to load the network once per process."""
    from tabicl import TabICLRegressor

    if hasattr(TabICLRegressor, "_load_from_disk"):
        return
    TabICLRegressor._load_from_disk, network = TabICLRegressor._load_model, []

    def load_once(regressor):
        if not network:
            regressor._load_from_disk()
            network.extend([regressor.model_, regressor.model_config_, regressor.model_path_])
        regressor.model_, regressor.model_config_, regressor.model_path_ = network

    TabICLRegressor._load_model = load_once


class TabICL(Forecaster):
    """TabICL (Inria, 2025): a tabular foundation model, not a time series one.

    Each timestep is a row of features (position, calendar, detected seasonal
    phases, covariates). The model predicts the future rows from the past ones
    in context, all horizons at once.
    """

    name = "TabICL"

    def __init__(self, max_context=2048, n_estimators=8):
        self.max_context = max_context
        self.n_estimators = n_estimators  # ensemble of views of the table, averaged

    def load(self):
        from tabicl.forecast import TabICLForecaster, _dispatch

        _dispatch.tqdm = lambda iterable, **kwargs: iterable  # no progress bar per series

        class Dispatcher(_dispatch.SeriesDispatcher):
            """8 worker processes share the GPU, since one series barely loads it; each loads the network once."""

            def _process_single(self, *args, **kwargs):
                _tabicl_load_once()
                return super()._process_single(*args, **kwargs)

            def _dispatch_gpu(self, train_tsdf, test_tsdf, **kwargs):
                chunks = np.array_split(train_tsdf.item_ids, min(8, len(train_tsdf.item_ids)))
                predictions = joblib.Parallel(n_jobs=len(chunks), backend="loky")(
                    joblib.delayed(self._run_gpu_batch)(train_tsdf.loc[c], test_tsdf.loc[c], gpu_id=0, **kwargs)
                    for c in chunks
                )
                return pd.concat(predictions)

        self.forecaster = TabICLForecaster(
            max_context_length=self.max_context, tabicl_config={"n_estimators": self.n_estimators},
        )
        engine = self.forecaster.predictor
        engine._dispatcher = Dispatcher(inference_fn=engine._inference_routine)

    def forecast(self, context, horizon, future_covariates=None, origins=None, freq="1h"):
        """``origins`` are the UTC times of the first forecast step, one per series."""
        n_series, n_context = context.shape
        step = pd.Timedelta(freq)
        if origins is None:
            origins = [pd.Timestamp("2000-01-01") + n_context * step] * n_series
        frames = []
        for i in range(n_series):
            # Paris time, so that the calendar features follow the local day
            timestamps = (pd.date_range(origins[i] - n_context * step, periods=n_context + horizon, freq=freq)
                          .tz_localize("UTC").tz_convert("Europe/Paris").tz_localize(None))
            frame = pd.DataFrame({"item_id": i, "timestamp": timestamps, "target": np.nan})
            frame.loc[:n_context - 1, "target"] = context[i]
            for j, values in enumerate(future_covariates[i] if future_covariates is not None else []):
                frame[f"covariate{j}"] = values
            frames.append(frame)
        frames = pd.concat(frames)
        past = frames.groupby("item_id").head(n_context)
        future = frames.groupby("item_id").tail(horizon).drop(columns="target")
        pred = self.forecaster.predict_df(past, future_df=future, quantiles=QUANTILES)
        return pred[QUANTILES].to_numpy().reshape(n_series, horizon, len(QUANTILES))
