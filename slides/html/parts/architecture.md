@section{What a forecasting model is made of}{Backbones, training masks, data, tokens, normalization}

---

# Decoders and recurrent models both read the context left to right

@cols[1.4fr 1fr]{
  @svg[steps=rec|causal_cost]{img/causal.svg}
}{
  @small
  - **Decoder**: causal attention, as in language models. TimesFM 2.5, Moirai 2.0, Sundial.
  +<2> **Recurrent**: a state tracks the level and the phase. xLSTM (TiRex, TiRex-2), linear RNN (TempoPFN), state space (Mamba4Cast).
  +<3> **Cost**: quadratic in the context for attention, linear for a state, which compresses the past: its mixer decides what is kept.
}

@uncover<4->{
> A state escapes the square of the context. The price: finding the right mixer.
}

<p class="sources">TimesFM @cite{timesfm} · Moirai 2.0 @cite{moirai2} · Sundial @cite{sundial} · TiRex-2 @cite{tirex2} · TiRex @cite{tirex} · TempoPFN @cite{tempopfn} · Mamba4Cast @cite{mamba4cast}</p>

---

<!-- .slide: class="vcenter" -->

# Both roll out patch by patch, and errors pile up at long horizons

@cols[1.4fr 1fr]{
  @svg[steps=fix]{img/decoder.svg}
}{
  @small
  - **Roll out**: predict the next patch, append it, repeat. Errors feed back.
  - **Little data**: TimesFM trains on 100B points, about 3B patch tokens. Llama 3 trains on 15T tokens.
  +<2> **Fix**: keep the causal backbone, mask the horizon, fill it in one pass.
}

@uncover<3->{
> Causal backbones survive by giving up generation.
}

<p class="sources">Llama 3 @cite{llama3} · TimesFM 3 @cite{timesfm3} · TimesFM @cite{timesfm} · TiRex @cite{tirex} · t0 @cite{t0} · Timestral @cite{timestral} · Toto 2.0 @cite{toto2} · Sundial @cite{sundial}</p>

---

# Encoders fill the future in one pass, reading the context both ways

@cols[1.4fr 1fr]{
  @svg[steps=enc_cost]{img/encoder.svg}
}{
  @small
  - **One pass**: placeholder patches after the context, every token sees every other, both ways.
  +<2> **Cost**: no cache, each new forecast re-encodes the whole context.
}

@uncover<3->{
> Reading both ways costs a full re-encoding at every new forecast origin.
}

<p class="sources">Chronos-3 @cite{chronos3} · Chronos-2 @cite{chronos2} · Moirai @cite{moirai} · Moment @cite{moment}</p>

---

# Which mask to train with: the next patch, random patches, or a contiguous block

@svg[steps=random|cpm|num|infer]{img/masks.svg}

@uncover<6->{
> Only the contiguous block trains what the forecast asks.
}

<p class="sources">TiRex @cite{tirex} · Moment @cite{moment}</p>

---

# Contiguous patch masking keeps short and long horizons good at once

@cols[1fr 1fr]{
  - @alert{TiRex}: hide a contiguous span, predict it from the rest.
  - At inference, the span is the horizon.
  - Reused by TiRex-2, Toto 2.0, t0, TimesFM 3.
}{
  @uncover<2->{

| Training | CRPS |
|---|---|
| next patch, rollout | 0.445 |
| all patches at once | 0.424 |
| @alert{CPM} | @alert{0.411} |

@muted{GIFT-Eval, TiRex Table 1}
  }
}

@uncover<3->{
> The only masking objective with a published ablation for forecasting.
}

<p class="sources">TimesFM 3 @cite{timesfm3} · TiRex-2 @cite{tirex2} · TiRex @cite{tirex} · t0 @cite{t0} · Toto 2.0 @cite{toto2} · GIFT-Eval @cite{gifteval}</p>

---

# Data is a mix of real corpora and synthetic generators

@cols{
  @card[muted]{Real, augmented}{Chronos corpus, GIFT-Eval pretraining, mixed and resampled (TSMixup).}
}{
  @card{Real plus synthetic}{Gaussian processes (KernelSynth), AR, ETS, causal priors for covariates. TiRex-2, t0, Chronos-2.}
}{
  @card[accent]{Synthetic only}{Chronos-2-Synth, TempoPFN, Timestral stage 1 come close. TabICL never saw a time series.}
}

> Compute is small: t0-alpha trained in 28 hours on 4 H100.

<p class="sources">Chronos-2 @cite{chronos2} · Chronos @cite{chronos} · TiRex-2 @cite{tirex2} · t0 @cite{t0} · Timestral @cite{timestral} · TabICL @cite{tabicl2} · TempoPFN @cite{tempopfn} · GIFT-Eval @cite{gifteval}</p>

---

# What is a token for a time series?

@svg[steps=value|patch|row]{img/tokens.svg}

@uncover<5->{
> Patches won: few tokens for a long context, each one a piece of shape.
}

<p class="sources">Chronos @cite{chronos} · TimesFM @cite{timesfm} · Chronos-2 @cite{chronos2} · TabPFN-TS @cite{tabpfnts} · TabICL @cite{tabicl2}</p>

---

# Each series is normalized on its own context

@cols[1.45fr 1fr]{
  @svg[steps=norm|asinh]{img/normalize.svg}
}{
  @small
  - **Raw**: two counters of the same week, 60 times apart in scale.
  +<2> **Standardize** with the mean and std of the context, frozen at the origin, or the future leaks in.
  +<3> **arcsinh**: linear near 0, logarithmic on spikes. @muted{Chronos-2, TiRex-2, t0, Timestral, Toto 2.0, TimesFM 3.}
}

@uncover<4->{
> Shared by all, but no published ablation backs arcsinh.
}

<p class="sources">Chronos-2 @cite{chronos2} · TiRex-2 @cite{tirex2} · t0 @cite{t0} · Timestral @cite{timestral} · Toto 2.0 @cite{toto2} · TimesFM 3 @cite{timesfm3}</p>

---

# How long should a patch be? It depends on the backbone

@cols[1fr 1.35fr]{
  @small
  - Encoder and decoder, 260M, same data mix and 100k steps: only the patch size changes.
  - MASE on 10,000 held-out KernelSynth series, by horizon.
  +<2> **Encoder, one pass**: patch 8 wins at every horizon.
  +<3> **Decoder, patch by patch**: the best patch grows with the horizon. At patch 16, MASE goes from 0.62 to 3.36 as the horizon grows from 16 to 512.
}{
  @img[width=100%]{img/patch_size/mechanism_heatmap_enc_dec.png}
}

@uncover<4->{
> Patch size trades compute and accuracy, with model size, training and data.
}

<p class="sources">Patch size @cite{yehya}: also 97 GIFT-Eval tasks, where the decoder is best at 64 · Chronos-2 @cite{chronos2}</p>
