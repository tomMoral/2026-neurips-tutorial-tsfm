@section{Covariates}{What the series alone cannot know}

---

# Covariates come in three kinds, and the future of some is known

@cols{
  @card[muted]{Past only}{Observed up to the origin. The weather so far. @muted{24 fev-bench tasks}}
}{
  @card[accent]{Known future}{Known over the horizon too. Calendar, holidays, planned events. @muted{30 tasks}}
}{
  @card{Static}{One value per series. The site of the counter. @muted{19 tasks}}
}

> Unlike other fields, part of the input is known in the future.

<p class="sources">fev-bench @cite{fevbench}</p>

---

# Covariates enter as extra rows of the same token grid

@svg{img/grid_rows.svg}

@small
@cols{
  One row of patches per covariate. Known-future rows fill the horizon. A static covariate is a row constant in time.
}{
  Or a regression on the side (TimesFM XReg), or table columns (TabICL).
}

<p class="sources">TimesFM @cite{timesfm} · TabICL @cite{tabicl2}</p>

---

# Alternating attention: along time, then across variates

@svg[steps=vl|both]{img/crisscross.svg}

@uncover<3->{@small{The idea comes from tables: TabICL attends along rows, then columns.}}

@uncover<4->{@small{Without variate layers, TiRex-2 loses @alert{18.7} points on fev-bench covariate tasks, none on GIFT-Eval.}}

@uncover<5->{
> Variate attention pays off through covariates.
}

<p class="sources">TabICL @cite{tabicl} · TiRex-2 @cite{tirex2} · fev-bench @cite{fevbench} · GIFT-Eval @cite{gifteval}</p>

---

# Attention masks decide who reads whom

@svg[steps=mask]{img/grid_mask.svg}

@small
@cols{
  Otherwise the target's future leaks back through a known-future row @muted{(t0)}.
}{
  TiRex-2 without the mask: @alert{−8.1} points, more than without covariates (−6.6).
}

Past-only covariates are forecast with the target. With CPM, only the target and these rows are masked: known-future rows stay visible over the horizon @muted{(t0)}.

<p class="sources">TiRex-2 @cite{tirex2} · t0 @cite{t0}</p>

---

# Real data has few covariates, so models learn them from a causal prior

@svg[steps=edges|roles]{img/dag_prior.svg}

@small
@cols{
  A random lagged DAG over GP, AR or ETS series, then a role per node.
}{
  Like TabPFN and TabICL, over series instead of rows. @alert{Caveat}: never ablated on covariate tasks.
}

<p class="sources">TabICL @cite{tabicl2} · TabPFN @cite{tabpfn} · t0 @cite{t0} · TiRex-2 @cite{tirex2} · Chronos-2 @cite{chronos2} · CauKer @cite{cauker}</p>

---

<!-- .slide: class="fig-short" -->

# Many sites: a batch, a joint forecast, or cross-learning

@svg[steps=joint|cross]{img/multiseries.svg}

@small
@cols{
  @uncover<2->{**Multivariate**: you declare which series form one sample, like both directions of a street.}
}{
  @uncover<3->{**Cross-learning**: every series of the batch reads every other. Mixing forecast origins leaks the future.}
}

@uncover<4->{
> Multivariate is a structure you give. Cross-learning is a structure the model has to find.
}
