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
