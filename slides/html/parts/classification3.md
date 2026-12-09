@section{TimeEE}{From linear probing to in-context learning}

---

# From Mantis embeddings to in-context learning

@small{
**Mantis + linear probe**

<ul class="marks">
<li><svg viewBox="0 0 16 16" style="height: .9em; width: .9em; vertical-align: -.1em; margin: 0 .35em 0 0"><path d="M2 8.5l4 4 8-9" fill="none" stroke="#14e01b" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg>Rich pretrained embeddings from signal, differences and patch statistics.</li>
<li><svg viewBox="0 0 16 16" style="height: .9em; width: .9em; vertical-align: -.1em; margin: 0 .35em 0 0"><path d="M2 8.5l4 4 8-9" fill="none" stroke="#14e01b" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg>Lightweight classifier on labelled embeddings to obtain test predictions.</li>
<li><svg viewBox="0 0 16 16" style="height: .9em; width: .9em; vertical-align: -.1em; margin: 0 .35em 0 0"><path d="M3 3l10 10M13 3L3 13" fill="none" stroke="#b8140b" stroke-width="2.6" stroke-linecap="round"/></svg>Frozen encoder doesn't leverage train labels.</li>
</ul>

**An alternative: in-context learning**

- Like tabular foundation models: provide labelled examples as context.
- Predict queries without fitting a new classifier.

$$z=f_\theta(x),\ \hat y=g_\phi(z) \quad\longrightarrow\quad \hat y=F_\theta(\{(x_i,y_i)\},x)$$
}

> Can we generate meaningful synthetic tasks without manual annotation?

---

# How can we generate labelled time-series tasks?

**Start with a dynamical system:** vector autoregression with exogenous input (VARX).

$$y_t = \underbrace{\colorbox{#d2e2da}{$\displaystyle\sum_{k=1}^{p} A_k y_{t-k}$}}_{\text{past dynamics}} + \underbrace{\colorbox{#d4e2ea}{$\displaystyle\sum_{j=0}^{s} B_j x_{t-j}$}}_{\text{external input}} + \underbrace{\colorbox{#f0e1c9}{$\displaystyle\epsilon_t$}}_{\text{noise}}, \qquad \epsilon_t\sim\mathcal N(0,\Sigma)$$

@small{
- $y_t$: generated multivariate signal. $x_t$: external driving signal.
- $A_k,B_j$: weighted dependencies at different time lags.
- Choose a class-specific regime, then simulate many recordings.
}

---

# Synthetic classes from different dependency graphs

@cols[1fr 1.1fr]{
  @img[height=330px, center]{img/classif/timee-generation-graphs.svg}
}{
  **Structural variation**

  - Start from a shared dependency graph.
  - Drop different edges to define classes.
  - Simulate many signals per class.

  @small{Graph topology = class label}
}

<p class="sources">TimeEE @cite{timee}</p>

> Class membership is determined by the graph topology.

---

# Synthetic classes from variations in the input

@cols[1.45fr 1fr]{
  <div class="gen-row">
    <span>Shared graph</span><span></span><span>Class-dependent signals</span>
    <img src="img/classif/timee-generation-shared.svg"><span class="gen-arrow">⟶</span><img src="img/classif/timee-generation-signals.svg">
  </div>
}{
  **Signal variation**

  - Graph fixed.
  - Warp inputs at different speeds.
  - Speed range defines class.
}

<p class="sources">TimeEE @cite{timee}</p>

> Class membership is determined by variations in the input.

---

# TimeEE architecture

@cols{
  **1. Tokenization and label conditioning**

  @img[height=320px, center]{img/classif/timee-arch-top.svg}
}{
  @uncover<2->{
  **2. Encoder and in-context prediction**

  @img[height=320px, center]{img/classif/timee-arch-bottom.svg}
  }
}

<p class="sources">TimeEE @cite{timee}</p>

---

# In-context pretraining

<div style="width: 70%; margin: 0 auto">

@svg{img/classif/icl-pretraining.svg}

</div>

$$\mathcal L(\theta)=-\sum_{q\in Q}\log\hat p_\theta(c_q\mid S,x_q)$$

@small{
- **Support labels**: model inputs that define the current task.
- **Query labels**: hidden from the input, targets for cross-entropy.
- **Pretraining**: update weights, repeat over new synthetic tasks.
}

> Supervised pre-training that gives test labels directly

---

# What changes compared with Mantis?

- **Cross-series attention**: let the model attend to the labelled training set.
- **Class embeddings**: inject known train labels into patch features.
- **ICL module**: combine labelled train and test representations to predict.

---

# Are HAR centroids close to their class-embeddings?

@img[width=88%, center]{img/classif/har-timee-class-embeddings.svg}

<p style="text-align: center; font-size: .8em; color: var(--tm-muted)">● HAR class centroids &emsp; △ learned class embeddings</p>

> Class embeddings are not class prototypes!

---

# Effect of shuffled support labels

@img[height=320px, center]{img/classif/har-timee-support-control.svg}

> Shuffled support labels affect both embedding quality and ICL predictions.

---

# TimeEE: temporal attention across heads

@img[width=100%, center]{img/classif/har-timee-temporal-heads.svg}

@tiny{@muted{Block 1, fixed WALKING query. Orange: P4 row. C = CLS, P = patch. Independent logarithmic color scales per head.}}

> Different heads attend to class embeddings and/or patches.

---

# From TimeEE patches to in-context predictions

@img[height=270px, center]{img/classif/har-timee-stage-accuracy.svg}

@tiny{@muted{Probes: 60 supports + 7,292 training queries. ICL: 60 supports only. Probes concatenate channel features. ICL averages channel probabilities.}}

> Linear probing before the ICL module achieves the highest performance.
