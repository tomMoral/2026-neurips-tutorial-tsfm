@section{Foundation models for time series}{Pretrain once, forecast anything}

---

# A foundation model is pretrained once on broad data, then reused without training

<tm-flow>
  <tm-node id="data" heading="Broad data" tone="muted">many domains<br>no labels</tm-node>
  <tm-node id="pre" heading="Pretraining">self-supervised<br>once, at scale</tm-node>
  <tm-node id="use" heading="Reuse" tone="accent">zero-shot<br>fine-tuning<br>in-context</tm-node>
  <tm-edge from="data" to="pre" step="1"></tm-edge>
  <tm-edge from="pre" to="use" step="2"></tm-edge>
</tm-flow>

@uncover<3->{Text: BERT, GPT. Images: MAE, DINO, CLIP. Time series: Chronos, TimesFM, TiRex, t0, Timestral.}

> One expensive training, then many cheap uses.

---

# The pretext task needs no labels: hide part of the data, then predict it

@cols{
  @card{Masked modelling}{Hide random tokens, predict them from both sides. BERT for text, MAE for images (75% of the patches hidden).}
}{
  @card[accent]{Next-token prediction}{Predict each token from the ones before it. GPT for text.}
}

@pause
For a series, the natural mask is @alert{the future}: hide the last patches and predict them.

> Forecasting is a pretext task that comes for free.

---

# Time series are harder to pool than text

- **No shared vocabulary**: values are real numbers, not words.
- **Any scale**: 0.01 to 10⁹, in any unit.
- **Any frequency**: milliseconds to years.
- **Short series**: a few hundred points, not billions of tokens per document.

@pause
Two answers, shared by every recent model: @alert{normalize each series} on its own context, then cut it into @alert{patches} that play the role of tokens.

---

# Forecasting is a masked autoencoder, with the future masked

@svg[steps=patches|mask|tokens+model|forecast]{img/mae.svg}

> Training hides the last patches of a window and scores the predicted quantiles.

---

# Three ways to feed the pretraining: real, synthetic, or both

@cols{
  @card[muted]{Real corpora, augmented}{Public datasets, mixed and resampled (TSMixup). **Chronos**: 28 datasets, 84B points. **TimesFM 2.5**: GIFT-Eval pretrain, Wikipedia, Google Trends.}
}{
  @card{Real plus synthetic}{Gaussian processes (KernelSynth), ARMA, ETS, causal SCMs for covariates. **Chronos-2**: all multivariate data synthetic. **TiRex**: 15M GP series. **t0**: 4 synthetic families.}
}{
  @card[accent]{Synthetic only}{**Timestral** stage 1. **TabICL** and **TabPFN**: synthetic tables, never a time series.}
}

> Synthetic data teaches what real corpora lack: covariates, couplings, long patterns.

---

# Training comes in stages: short windows first, then long contexts

| Model | Stage 1 | Then |
|---|---|---|
| Chronos-2 | context 2048 | extended to 8192 |
| TiRex-2 | 700k steps, context 2048 | long-context post-training, 8192 |
| Timestral | synthetic only, context 8192 | real + synthetic, 4× longer context |
| t0-alpha | 10% multivariate | curriculum up to 40% multivariate |

> The recipe matters as much as the corpus, and most cards say little about it.

---

# Two architectures dominate: bidirectional encoders and causal decoders

@img[width=56%, center]{img/attention.svg}

@small
@cols{
  Every token reads every other one. The future placeholders see the whole context at once.
}{
  Each token reads only its past, as in a language model. The future comes last.
}

---

# Encoder-only: the future patches are filled in one pass

@cols[1.2fr 1fr]{
  - **Chronos-2**: T5 encoder, 120M. Context patches, a separator token, then placeholder patches for the future.
  - Up to 64 patches, 1024 steps, in one forward pass.
  - Known-future covariates sit naturally in the future patches.
}{
  @card{Trade-off}{Simple direct forecasts. The whole sequence is re-encoded for every forecast.}
}

> The masked autoencoder view, taken literally.

---

# Decoder: causal over time, the future produced at the end

@cols[1.2fr 1fr]{
  - **TimesFM 2.5**: decodes 128 steps at a time, autoregressively.
  - **TimesFM 3**, **t0**: masked future patches, one pass.
  - **Timestral**: forecast tokens that read the causal context.
}{
  @card{Trade-off}{Every prefix is a training example, which makes training efficient. Contexts up to 32k steps (Timestral).}
}

> Decoders now also fill masked future patches in one pass: the two families converge.

---

# Where each model sits

@small

| Model | Backbone | How the future is produced |
|---|---|---|
| Chronos | encoder-decoder (T5) | sampled token by token |
| Chronos-Bolt | encoder-decoder | 64 steps direct |
| Chronos-2 | encoder-only | placeholder patches, one pass |
| TimesFM 2.5 | decoder | 128-step patches, autoregressive |
| TimesFM 3, t0 | decoder | masked future patches, one pass |
| Timestral @alert{Paris} | causal + forecast tokens | up to 1024 steps per pass |
| TiRex, TiRex-2 | recurrent xLSTM | masked patches through the state |

> A third road, recurrence, scales linearly with the context.
