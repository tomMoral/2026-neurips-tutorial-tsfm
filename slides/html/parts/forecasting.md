<!-- .slide: class="part-slide" -->

<div class="part-num">Part 1</div>

# Time series foundation models for forecasting

From one bike counter to the design of the 2026 models.

---

<!-- .slide: class="vcenter" -->

# Forecasting predicts the future from the past, up to a horizon

@cols[2.1fr 1fr]{
  @img[width=100%]{img/forecast_setup.svg}
}{
  - **Context**: the history the model reads.
  - **Origin**: the last observed time.
  - **Horizon**: how many steps ahead.
}

---

# Forecasting models multiply, and so do their benchmarks

@img[width=90%, center]{img/forecast_timeline.svg}

@small{
- Each lab iterates on its own family: TimesFM, Chronos, Moirai, Toto, TiRex.
- Benchmarks moved from fixed archives to fresh or live data.
}

<p class="sources">ProbTS @cite{probts} · GIFT-Eval @cite{gifteval} · BOOM @cite{toto} · fev-bench @cite{fevbench} · TS-Arena @cite{tsarena} · TIME @cite{timebench} · FETS @cite{fets} · EnergyBench @cite{energybench} · CREF @cite{cref}</p>

---

# Forecasting is next-token prediction on numbers

@svg[steps=ts]{img/next_token.svg}

@uncover<3->{
> Every series labels itself with its future: pretraining trains forecasting itself.
}

---

# The series becomes tokens, the future masked tokens

@svg[steps=patches|tokens|model+forecast]{img/mae.svg}

@uncover<4->{
> Long contexts are affordable: 8192 steps become 256 tokens.
}

<p class="sources">TimesFM @cite{timesfm}</p>

---

# Four backbones predict the future from the same tokens

@svg[steps=dec2|rec|enc|tab]{img/backbones.svg}

@uncover<6->{
> The decoder of language models is only one of these four backbones.
}

---

# A point forecast hides the uncertainty, so we predict distributions

@cols[1.5fr 1fr]{
  @img[width=100%]{img/fan_chart.svg}

  @tiny{@muted{Quantiles of the same hour over the 8 previous weeks, Bd Sébastopol, June 2025.}}
}{
  - The median as the point forecast.
  - Quantiles give prediction intervals.
  - Sample paths give joint scenarios.
}

> A decision weighs the possible outcomes, not only the most likely one.

---

# The head predicts quantiles, trained with the pinball loss

@cols[1fr 1.15fr]{
  @small
  - **Head**: for each step, one $\hat y_q$ per level $q$ from 0.1 to 0.9.
  +<2> **Loss**: the pinball loss, summed over levels, averaged over steps.
  $$\rho_q(y, \hat y_q) = \max\big(q\,(y - \hat y_q),\ (q - 1)(y - \hat y_q)\big)$$
  +<3> **Why**: too low costs $q$, too high $1 - q$. The minimum is at $P(y \le \hat y_q) = q$.
  +<4> **Order**: sorted at inference @muted{(TimesFM 3, TiRex-2)}, or built in, $\hat y_{q_{k+1}} = \hat y_{q_k} + \mathrm{softplus}(z_k)$ @muted{(Chronos-3, t0, Timestral)}.

  @uncover<5->{
> A quantile grid instead of<br>a softmax on the next token.
  }
}{
  @uncover<2->{@img[height=230px, center]{img/pinball.svg}}

  @uncover<4->{@img[height=165px, center]{img/softplus.svg}}
}

<p class="sources">Moirai 2.0 @cite{moirai2} · TimesFM 3 @cite{timesfm3} · TiRex-2 @cite{tirex2} · Chronos-3 @cite{chronos3} · t0 @cite{t0} · Timestral @cite{timestral}</p>

---

<!-- .slide: class="eq-small" -->

# Summed over levels, the pinball loss approximates the CRPS

@cols[1.3fr 0.9fr]{
  @small
  - **CRPS** (Continuous Ranked Probability Score): the squared gap between the forecast CDF $F$ and the step at the truth $y$.

  $$\mathrm{CRPS}(F, y) = \int \big(F(z) - \mathbb{1}\{y \le z\}\big)^2 dz$$
  @uncover<2->{$$\phantom{\mathrm{CRPS}(F, y)} = 2\int_0^1 \rho_q\big(y, F^{-1}(q)\big)\, dq$$}
  +<2> Over all levels, it is the pinball loss, which 9 levels discretize.
  +<3> Calibration and sharpness in one number. A point forecast gets the absolute error.
}{
  @img[width=100%]{img/crps.svg}

  @tiny{@muted{9 quantiles of 8 a.m., the 8 previous weeks, Sébastopol, 3 June 2025.}}

  @uncover<6->{@tiny{**Chronos-3**: 103 levels, from 0.001 to 0.999, and a head for the quantiles of a window's sum, max and min.}}
}

@uncover<5->{
> Quantiles are per step: a week's 90% is not the sum of the hourly 90%.
}

<p class="sources">CRPS @cite{gneiting2007} · Chronos-3 @cite{chronos3}</p>

---

# Forecasts are evaluated forward in time, from many origins

@svg[steps=rolling|leak]{img/rolling_origins.svg}

@cols{
  @uncover<2->{@small{**Rolling origins**: forecast from many dates, each with only the past before it.}}
}{
  @uncover<3->{@small{**Labels are inputs**: a random split, or a scaler fit on the whole series, leaks the truth.}}
}

@uncover<4->{
> Split by time, never at random.
}

---

# Evaluation must keep the training corpus out of the test set

@cols[1.2fr 1fr]{
  - Only @alert{6%} of 401 datasets never trained any of 22 models.
  - Chronos-3 removes every fev-bench and TIME series from training, matched by value.
  - Answers: self-reported overlap @muted{(fev-bench)}, new datasets @muted{(TIME)}, live forecasts before the data exists @muted{(EnergyBench, CREF)}, diverse benchmarks @muted{(TSRadar)}.
}{
  @card{TSRadar (?)}{We are building an extendable benchmark: one command to compare the models on your own data, with Elo rankings.<br><br>More at the end :)}
}

> Test on your own data, as we do with the bikes.

<p class="sources">Chronos-3 @cite{chronos3} · fev-bench @cite{fevbench} · TIME @cite{timebench} · EnergyBench @cite{energybench} · CREF @cite{cref} · Leakage @cite{meyer}</p>

---

# Scaled metrics make series comparable

@cols{
  @img[width=100%]{img/metric_mase.svg}

  @small{**MASE** (mean absolute scaled error): the error of the median over that of the seasonal naive forecast (same hour last week). Below 1 beats it.}
}{
  @img[width=100%]{img/metric_wql.svg}

  @small{**WQL** (weighted quantile loss): the pinball loss $\rho_q$ over levels and steps, divided by $\sum |y|$.}
}{
  @img[width=100%]{img/metric_coverage.svg}

  @small{**Coverage**: how often the truth falls in the 80% interval. It should be close to 0.8.}
}

> Point accuracy and calibration are measured separately.
