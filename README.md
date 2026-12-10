<div align="center">

# Time series foundation models

**From Paris bikes to EEG · a hands-on tutorial at NeurIPS Paris 2026**

<img src="slides/html/img/cover_strip.svg" alt="A week of Paris bike traffic next to an EEG recording" width="90%">

[![Notebooks](https://github.com/tomMoral/2026-neurips-tutorial-tsfm/actions/workflows/notebooks.yml/badge.svg)](https://github.com/tomMoral/2026-neurips-tutorial-tsfm/actions/workflows/notebooks.yml)
[![Slides](https://github.com/tomMoral/2026-neurips-tutorial-tsfm/actions/workflows/slides.yml/badge.svg)](https://github.com/tomMoral/2026-neurips-tutorial-tsfm/actions/workflows/slides.yml)
[![License: BSD 2-Clause](https://img.shields.io/badge/license-BSD%202--Clause-blue.svg)](LICENSE)

</div>

A time series foundation model (TSFM) is pretrained once on a large corpus of series.
It then forecasts, classifies or embeds a new series with no training on it, or with only a few labels.
This tutorial shows what these models do well, where they fail, and how to test them on your own data.
Each part has a notebook that runs on a free Colab GPU.

## Notebooks

| | Notebook | What you do | Author |
|---|---|---|---|
| **1** | [**Forecasting**](01-forecasting.ipynb)<br>[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomMoral/2026-neurips-tutorial-tsfm/blob/main/01-forecasting.ipynb) | Forecast the hourly traffic of the Paris bike counters zero-shot with Chronos-2, Chronos-3, TimesFM 3, TiRex-2, Timestral, t0 and TabICL. Evaluate on many forecast origins, then add the calendar, the weather, other streets and a year of history. | Thomas Moreau |
| **2** | [**Classification**](02-classification.ipynb)<br>[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomMoral/2026-neurips-tutorial-tsfm/blob/main/02-classification.ipynb) | Recognize an activity from a phone sensor (UCI HAR). Compare a raw baseline, Mantis embeddings with a linear probe, and in-context classification with TimeEE, then run one step of Mantis pretraining. | Ievgen Redko |
| **3** | [**EEG**](03-eeg-application.ipynb)<br>[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomMoral/2026-neurips-tutorial-tsfm/blob/main/03-eeg-application.ipynb) | Load four classic EEG tasks (sleep staging, brain age, motor imagery, seizures) and probe frozen EEG foundation models on them. Bonus sections cover alignment across subjects, spatial attention and label efficiency. | Théo Gnassounou |

The notebooks keep their outputs, so you can read them without running anything.
To run them, choose a GPU runtime on Colab (*Runtime > Change runtime type*).
On a CPU, the forecasting notebook switches to a fast mode with fewer forecast origins.
The classification notebook needs the UCI HAR dataset: its first cell says where to put it.

## Slides

The tutorial is presented with the HTML deck in [`slides/html/`](slides/html/).
To view it, run `python slides/html/present.py`: it serves the deck and opens it in your browser.
Press F for full screen, S for the speaker view and Esc for the overview.
See [its README](slides/html/README.md) to edit the slides or export them to PDF.

The beamer slides in [`slides/`](slides/) are also available as a [PDF](https://github.com/tomMoral/2026-neurips-tutorial-tsfm/releases/download/slides/tsfm_tutorial.pdf).
The `Slides` workflow rebuilds them on every change to `slides/` on `main`.
To build them locally, run `latexmk -pdf -outdir=build tsfm_tutorial.tex` in `slides/`.

## Setup

To run the notebooks locally:

```bash
mamba env create -f environment.yml
conda activate ml-time-series
```

For a CUDA GPU on Linux, install PyTorch first from [pytorch.org](https://pytorch.org/get-started/), as explained at the top of [`environment.yml`](environment.yml).

## Repository layout

| Path | Content |
|---|---|
| [`tsfm_utils.py`](tsfm_utils.py) | Data loaders, metrics and one wrapper per model, all with the same `predict(context, horizon)` method |
| [`data/`](data/) | The Paris bike counts and the Paris weather ([Open-Meteo](https://open-meteo.com/), CC BY 4.0) |
| [`solutions/`](solutions/) | Solutions to the notebook exercises |
| [`slides/`](slides/) | The beamer slides with the scripts of their figures, and the HTML deck in `slides/html/` |
| [`notes/`](notes/) | The session plan and the model cards |
| [`tools/`](tools/) | Helpers for the notebooks: classification utilities, the sealed forecast, and the scripts that check and run them |

## Speakers

| | |
|---|---|
| **Thomas Moreau** | Inria, MIND team |
| **Ievgen Redko** | Schneider Electric |
| **Théo Gnassounou** | EPFL, ECEO team |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).
The `Notebooks` workflow checks the notebook conventions and runs every notebook with its exercises replaced by their solutions.

## License

The code is released under the [BSD 2-Clause license](LICENSE).
