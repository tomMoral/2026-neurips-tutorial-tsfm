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

@cols[1.5fr 1fr]{
```python
import tsfm_utils as tu

for model in [tu.Chronos2(), tu.TimesFM3(), tu.TiRex2(), tu.T0()]:
    q = model.predict(context, horizon)  # quantiles, per step
```

@small{
- Eight models behind one interface, on Colab with a GPU.
- Your own series: change the context, keep the rest.
}
}{
  @img[height=170px, center]{img/repo_qr.svg}

  <p style="text-align: center; font-size: .6em; margin: .2em 0">github.com/tomMoral/<br>2026-neurips-tutorial-tsfm</p>
}

> Trying a foundation model on your data takes one line.

---

# Open challenges: scores are averages, decisions are not

@img[width=84%, center]{img/challenge_holidays.svg}

@small{
- Benchmarks average over all windows. A decision hangs on the weeks that matter, or on a what-if: a closed street, a strike.
}

> Evaluate where decisions are made, not only on average.

---

# Open challenges: long contexts

@small{
- A yearly pattern needs a year of hourly history: more than 8,760 steps.
- Models are trained on shorter windows, and beyond them the extra history does not help: it is cut, or the forecast gets worse than from a shorter context on the same series.
}

> Training must catch up with the context the data needs.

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
