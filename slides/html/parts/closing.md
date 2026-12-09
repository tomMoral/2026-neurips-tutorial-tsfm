<!-- .slide: class="recipe" -->

# The recipe in one picture

<tm-flow>
  <tm-node id="norm" heading="Normalize" tone="muted">per series</tm-node>
  <tm-node id="patch" heading="Patch" tone="muted">16-32 steps, projected</tm-node>
  <tm-node id="attn" heading="Attend">time, variates</tm-node>
  <tm-node id="hor" heading="Predict" tone="accent">quantiles</tm-node>
  <tm-edge from="norm" to="patch" step="1"></tm-edge>
  <tm-edge from="patch" to="attn" step="2"></tm-edge>
  <tm-edge from="attn" to="hor" step="3"></tm-edge>
</tm-flow>

@uncover<5->{@small{@cols{
  @card{Backed by an ablation}{One-pass horizon (TiRex), quantile head (Moirai 2.0), patch size with the backbone (our study), variate attention for covariates (TiRex-2).}
}{
  @card[muted]{Convention}{arcsinh, how many variate layers. Shared, never ablated.}
}}}

@uncover<6->{
> Each stage differs from its counterpart in a language model.
}

<p class="sources">TiRex-2 @cite{tirex2} · TiRex @cite{tirex} · Moirai 2.0 @cite{moirai2} · Patch size @cite{yehya}</p>

---

# Every model is one call away, in the notebook

<div class="code-small">

```python
import pandas as pd
import tsfm_utils as tu

H = 24 * 7                                     # horizon: a week
series = pd.read_parquet("my_series.parquet")  # hourly: a target, covariates known in advance
context = series.loc[:"2026-11-30", "target"].to_numpy()[None]       # (1, T)
covariates = series.loc[:"2026-12-07", ["cov"]].to_numpy().T[None]   # (1, 1, T + H)

for model in [tu.Chronos3(), tu.Timestral(), tu.T0(), tu.TimesFM3()]:
    q = model.predict(context, horizon=H, future_covariates=covariates)
```

</div>

@small{Eight models behind one interface, on Colab with a GPU: change the series, keep the rest.}

> Trying a foundation model on your data takes one line.

---

# Open challenges: scores are averages, decisions are not

@img[width=84%, center]{img/challenge_holidays.svg}

@small{
- Benchmarks average over all windows. A decision hangs on the weeks that matter: holidays, events.
}

> Evaluate where decisions are made, not only on average.

---

# Open challenges: long contexts

@small{
- A yearly pattern needs a year of hourly history: more than 8,760 steps.
- Training on such windows is costly: attention grows with the square of the context.
- Models are trained on shorter windows, and beyond them the extra history does not help: it is cut, or the forecast gets worse than from a shorter context on the same series.
}

> In-context learning must generalize beyond the training context.

---

# Open challenges: scenarios and what-ifs

@img[width=78%, center]{img/challenge_scenarios.svg}

@small{
- A band per hour is not a scenario: a week's total or the peak hour need joint paths. Encoders and direct quantile heads only give the band. Sampled rollouts give paths (Chronos, Sundial, Toto).
- What if it rains, or a street closes? Changing a known-future covariate should move the forecast for the right reason, and nothing checks it.
}

> Decisions need scenarios, and what-ifs we can trust.

<p class="sources">t0 @cite{t0} · Chronos-3 @cite{chronos3} · Chronos @cite{chronos} · Sundial @cite{sundial} · Toto @cite{toto}</p>

---

# Next: the same models read whole series to label them

@cols{
  @card{1. Forecasting}{Done: the bikes, eight models, one call.}
}{
  @card[accent]{2. Classification}{Mantis: embeddings of whole series, and what its attention looks at.}
}{
  @card[muted]{3. EEG}{Foundation models for brain signals: sleep, brain-computer interfaces, epilepsy.}
}

> From predicting the future to describing the past.

<p class="sources">Mantis @cite{mantis}</p>
