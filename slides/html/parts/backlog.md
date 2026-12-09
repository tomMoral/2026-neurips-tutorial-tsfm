@section{Backup}{Slides cut from the 60 min version, and forecasting basics the notebook covers}

--

# Local models fit each series, global models learn across series

@cols{
  @card[muted]{Local}{ARIMA, ETS: one small model per series, fitted on its own history.}
}{
  @card{Global}{One model trained on a panel of series, shared across all of them.}
}

A foundation model is a global model trained on a very wide panel, then used on series it never saw.

> The wider the panel, the less each new series has to teach.

--

# Classification assigns a label to a whole series

- Activity from the accelerometer of a phone.
- Sleep stage from a 30 s window of EEG.
- Type of a variable star from its light curve.

The model reads the whole window at once, there is no future to predict.

> Parts 2 (Mantis) and 3 (EEG) are about this task.

<p class="sources">Mantis @cite{mantis}</p>

--

# Evaluation must respect time

@cols[1.5fr 1fr]{
  @muted{Figure to make: the 2025 forecast origins of the notebook on a timeline (§3).}
}{
  - A random split leaks the future into training.
  - Rolling origin: forecast from several dates, with only the past before each one.
}

> Test on the future, from many origins.

--

# Always compare with the seasonal naive baseline

@cols{
  | Forecast, 2-week horizon | MASE |
  |---|---|
  | Seasonal naive (last week again) | 1.155 |
  | Best foundation model | @alert{0.926} |
}{
  Boulevard de Sébastopol, hourly, rolling origins in 2025. @muted{Notebook §3}
}

> A gain of 20%, not an order of magnitude.

--

# Off the main road: four other designs

@cols{
  @card[muted]{Encoder-decoder}{T5 as it is: Chronos quantizes values into words, Chronos-Bolt decodes 64 steps. The 2024 design.}
}{
  @card[muted]{MLP mixers}{No attention at all: TTM, about 1M parameters, mixes patches with small MLPs.}
}
@cols{
  @card[accent]{Tabular learners}{TabICL, TabPFN-TS: each time step is a row of calendar features. Never saw a series.}
}{
  @card[muted]{Reprogrammed LLMs}{Time-LLM, LLMTime: a frozen language model reads the series as text or embeddings @muted{[check]}.}
}

> Mixtures of experts (Time-MoE, Moirai-MoE) scale any family, they are not one.

<p class="sources">Chronos-Bolt @cite{chronosbolt} · Chronos @cite{chronos} · Moirai-MoE @cite{moiraimoe} · TTM @cite{ttm} · Time-MoE @cite{timemoe} · TabPFN-TS @cite{tabpfnts} · TabICL @cite{tabicl2} · Time-LLM @cite{timellm} · LLMTime @cite{llmtime}</p>

--

# Forecasting models stay a thousand times smaller than LLMs

@img[height=340px, center]{img/model_sizes.svg}

> Forecasters: 100M to 300M. LLMs: 17B to 42B active, up to 800B in all.

--

# Other roads lead to one-pass decoding

@cols{
  @card{CPM}{TiRex, t0, TimesFM 3. Masked patches inside the sequence. Long horizons eat into the context.}
}{
  @card[muted]{Future tokens}{Chronos-2. A separator, then placeholder patches read by a bidirectional encoder.}
}{
  @card[accent]{Forecast tokens}{Timestral. Separate learned tokens read the causal context, which stays whole.}
}

> No paper compares them on equal terms: an open question.

<p class="sources">Chronos-2 @cite{chronos2} · TimesFM 3 @cite{timesfm3} · TiRex @cite{tirex} · t0 @cite{t0} · Timestral @cite{timestral}</p>

--

# Text becomes a covariate: forecasts steered by a description of the future

@cols[1.2fr 1fr]{
  @small
  - Chronos-3 @muted{(December 2026)}: "traffic returns to this region on the 31st at noon, over 3 hours".
  - An LLM translates the text into statements, a text encoder embeds them, and each embedding becomes a token in front of the series.
  - Every layer attends to the text along with the history.
}{
  @card[accent]{Why it matters}{The future events that no calendar holds: a strike, a failover, a promotion. Until now they were out of reach of a zero-shot model.}
}

> A known-future covariate, written in words instead of numbers.

<p class="sources">Chronos-3 @cite{chronos3}</p>

--

# Other series are not covariates

| | Covariate | Another series |
|---|---|---|
| Role | an input | a target, with its own forecast |
| Future | sometimes known | never known |
| Attention | one way: never reads the target | both ways |
| How many | a few, 32 at most in TimesFM 3 | hundreds, the whole batch |
| Risk | leaking the observed future | a batch mixing origins leaks one into another |

> A covariate explains, another series resembles: the model uses them differently.

<p class="sources">TimesFM 3 @cite{timesfm3}</p>

--

# Training comes in stages, but no stage was ever ablated

| Model | Stage 1 | Then |
|---|---|---|
| Chronos-2 | context 2048 | extended to 8192 |
| TiRex-2 | context 2048 | long-context post-training, 8192 |
| Timestral | synthetic only | real + synthetic, longer context |
| t0-alpha | 10% multivariate | curriculum up to 40% |

> Context gains saturate near two seasonal periods: for hourly bikes, two weeks.

<p class="sources">Chronos-2 @cite{chronos2} · TiRex-2 @cite{tirex2} · t0 @cite{t0} · Timestral @cite{timestral}</p>

--

# Covariates differ by what we know when we forecast

<svg viewBox="0 0 720 250" style="display:block; margin: 1em auto 0; width: 80%; font-size: 13px">
  <rect x="20" y="25" width="400" height="185" fill="#e8e0cb"/>
  <line x1="420" y1="15" x2="420" y2="220" stroke="#716b5e" stroke-width="2"/>
  <text x="420" y="10" text-anchor="middle" fill="#a8680f" font-weight="600">forecast origin</text>
  <text x="220" y="238" text-anchor="middle" fill="#716b5e">past (context)</text>
  <text x="570" y="238" text-anchor="middle" fill="#716b5e">future (horizon)</text>
  <g stroke-width="4">
    <line x1="20" y1="60" x2="700" y2="60" stroke="#1f6f50"/><text x="28" y="50" fill="#1f6f50">static: location of the counter</text>
    <line x1="20" y1="105" x2="700" y2="105" stroke="#1f6f50"/><text x="28" y="95" fill="#1f6f50">known in the future: calendar, holidays</text>
    <line x1="20" y1="150" x2="420" y2="150" stroke="#a8680f"/><text x="28" y="140" fill="#a8680f">past only: observed weather</text>
    <line x1="20" y1="195" x2="420" y2="195" stroke="#24221d"/><text x="28" y="185" fill="#24221d">target: bike counts</text>
  </g>
</svg>

A weather forecast turns past-only weather into a known-future covariate, with errors.

> This vocabulary returns in the tour of design decisions.

--

# Real series are messy: gaps, outliers and counting artefacts

@img[width=90%, center]{img/missing_2025.svg}

Counters go offline for weeks, broken sensors report zeros, and the clock change makes days of 23 or 25 hours.

> Cleaning and checking the data comes before any model.

--

# A series rarely comes alone

@cols{
  @card{Channels}{Several measures of one system: both directions of a counter, the electrodes of an EEG.}
}{
  @card[accent]{Covariates}{Variables that drive the target: weather, holidays, prices.}
}{
  @card[muted]{Related series}{Many series of the same kind: every bike counter of Paris.}
}

> Using what comes with the target is where the gains are.

--

# Forecasting setups multiply: univariate, multivariate, with covariates, across series

@cols{
  @card{Univariate}{One counter, its own past only. @muted{Notebook §3}}
}{
  @card[accent]{With covariates}{Calendar known ahead, weather known only in the past. @muted{§7, §8}}
}{
  @card{Multivariate}{Both directions of one street, forecast jointly. @muted{§6}}
}{
  @card[accent]{Many series}{The 118 complete counters of Paris at once. @muted{§9}}
}

--

# Three years of models, and one design front in 2026

@cols[1.3fr 1fr]{
  - **2023-24**: borrow a language model as it is. Chronos turns values into words.
  - **2025**: patches, one-pass horizon, quantile heads.
  - **2026**: one design for the models with covariates: Chronos-2 and 3, TiRex-2, TimesFM 3, Toto 2.0, t0, Timestral.
}{
  @card[muted]{Not a consensus}{Spread by borrowing between labs, rarely re-tested. Moirai 2.0, Sundial and TiRex still differ.}
}

> We present the shared design, and say which parts an ablation backs.

<p class="sources">Chronos-2 @cite{chronos2} · Chronos-3 @cite{chronos3} · Chronos @cite{chronos} · TimesFM 3 @cite{timesfm3} · TiRex-2 @cite{tirex2} · TiRex @cite{tirex} · t0 @cite{t0} · Timestral @cite{timestral} · Toto 2.0 @cite{toto2} · Moirai 2.0 @cite{moirai2} · Sundial @cite{sundial}</p>

--

# References

@references
