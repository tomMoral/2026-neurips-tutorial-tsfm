@section{Where EEG foundation models stand}{A recipe the field agrees on, and the choices it leaves open}

---

# Timeline of EEG foundation models

@img[width=100%]{img/eeg_timeline.svg}

@small{
- Until 2025, each model was ranked by its own authors, on its own protocol.
- From mid-2025, benchmarks by third parties re-run many models on the same tasks.
- Pretraining corpora grew from 2,500 h (LaBraM) to over @alert{60,000 h} (REVE).
}

<p class="sources">LaBraM @cite{labram} · EEGPT @cite{eegpt} · CBraMod @cite{cbramod} · CSBrain @cite{csbrain} · LUNA @cite{luna} · REVE @cite{reve}</p>

---

# A shared recipe

@img[width=100%]{img/eeg_recipe.svg}

@small{
- Most early EEG FMs: a transformer trained to reconstruct masked patches.
- TUH, a US hospital archive, is the most used pretraining corpus.
- Borrowed from vision (MAE) and passed from paper to paper, @alert{rarely tested} in controlled comparisons.
}

<p class="sources">MAE @cite{mae} · Kuruppu et al., 2025 (preprint)</p>

---

# Handling any montage

@img[width=100%]{img/eeg_montage.svg}

@small{
- LaBraM looks up a vector for each electrode name, so an unknown name has no code.
- CBraMod computes a row's code from the rows listed next to it in the input.
- REVE computes the code from the 3D position, so close electrodes get close codes.
- BrainOmni also encodes sensor orientation and type, so EEG and MEG share one model.
}

<p class="sources">LaBraM @cite{labram} · CBraMod @cite{cbramod} · REVE @cite{reve}</p>

---

# Spatial and temporal attention

@img[width=100%]{img/eeg_attention.svg}

@small{
- In full attention every token sees all C·T tokens, already 660 for 22 channels over 30 s.
- In criss-cross attention, half of the heads look along time and half across electrodes.
- Sparse attention stays within neighbouring electrodes and short time windows.
- Space-then-time models summarise each second's channels into a few latents, then attend over time.
}

<p class="sources">CBraMod @cite{cbramod} · CSBrain @cite{csbrain} · EEGPT @cite{eegpt} · LUNA @cite{luna}</p>

---

# Pretraining objectives

@tiny{
| Target of the masked token | Models | What the model predicts |
|---|---|---|
| **Raw waveform** | CBraMod, REVE, LUNA | the samples of the hidden patch, mean squared error |
| **Discrete codes** (VQ) | LaBraM, NeuroLM, BrainOmni | a tokenizer maps each patch to one of K learned codes. Classify the code of the hidden patch. |
| **Band power** | SpecBraM @muted{(preprint)} | the power of the hidden patch per frequency band |
| **Latent** (JEPA-like) | EEGPT | a second encoder, a slow copy of the first, embeds the full input. Predict that embedding. |
}

@small{
- All four use the same masking and transformer, and only the target of a hidden patch changes.
- With VQ the tokenizer only builds the targets, and downstream the transformer reads the raw signal.
}

---

# Model scaling

@img[width=100%]{img/eeg_scaling.svg}

@small{
- OmniEEG-Bench @muted{(preprint)}: rank follows publication year (ρ = −0.40), not hours.
- Size, data and year are confounded, so there is @alert{no scaling law} for scalp EEG yet.
}

---

# Open questions

@img[width=96%, center]{img/eeg_open.svg}

> Next, we test these questions on real tasks with three of these models.
