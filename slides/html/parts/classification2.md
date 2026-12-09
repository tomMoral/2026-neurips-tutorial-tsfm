@section{Mantis}{Embedding-based classification

@img[height=170px, center]{img/classif/mantis-logo.png}}

---

# Mantis architecture

@img[width=100%, center]{img/classif/mantis-original-architecture.svg}

<p class="sources">Mantis @cite{mantisv2}</p>

---

# Contrastive pretraining

@cols{
  **Positive pair**

  @img[height=150px, center]{img/classif/mantis-positive-paris.png}
}{
  **Negative pair**

  @img[height=150px, center]{img/classif/mantis-negative-paris.png}
}

@small{
- **Positive pair**: two random crop-resize views of the same series.
- **Negative pairs**: views of different series in the batch.
- **Encoder** pulls positive embeddings together and pushes negatives apart.
}

<p class="sources">Mantis @cite{mantisv2}</p>

---

# From real-world to synthetic time series

@img[width=96%, center]{img/classif/cauker-pipeline-transparent.png}

@small{
- Gaussian processes introduce temporal patterns.
- Structural-causal model introduces shared clustering structure.
}

<p class="sources">CauKer @cite{cauker}</p>

---

# Synthetic data approaches real-data pretraining accuracy

@cols[1.05fr 1fr]{
  @img[width=100%]{img/classif/cauker-ucr-uea-pca.png}

  @tiny{@muted{PCA of original Mantis embeddings.}}
}{
  **Pre-training results**

  @small{
  | Data | Series | Accuracy |
  |---|--:|--:|
  | Synthetic data | 100K | 78.55% |
  | Original real data | 1.89M | 78.66% |
  }

  - Better sample-complexity
  - No accuracy drop
}

<p class="sources">CauKer @cite{cauker}</p>

---

# Token generator unit

<div style="width: 88%; margin: 0 auto">

@svg{img/classif/tokenizer-signal.svg}

</div>

> Encoding important time series priors into tokens

---

# From one channel to one patch feature

@img[width=100%, center]{img/classif/har-tokenizer-worked-patch.svg}

---

# Next: follow the raw-statistics branch

<div style="width: 88%; margin: 0 auto">

@svg{img/classif/tokenizer-stats.svg}

</div>

> Preserving measurement scale that is lost due to normalization

---

# Statistics branch: keep the raw patch means and deviations

@img[width=100%, center]{img/classif/har-tokenizer-patch-statistics.svg}

---

# Encoding statistics

@img[height=300px, center]{img/classif/har-scalar-walk-upstairs.svg}

> Simple statistics embeddings alone improve classification accuracy

---

# What each module contributes?

@img[height=390px, center]{img/classif/har-tokenizer-branch-probes.svg}

---

# Transformer backbone

@cols[.3fr 1fr]{
  @img[height=330px, center]{img/classif/mantis-backbone.svg}
}{
  - After the tokenizer: 32 patch tokens and a learned CLS token.
  - Six transformer blocks, eight attention heads per block.

  **What is learned by the transformer block?**
}

<p class="sources">Mantis @cite{mantisv2}</p>

---

# Looking into attention (1)

@img[height=290px, center]{img/classif/har-attention-local-heads.svg}

@tiny{@muted{Block 1, fixed WALKING `total_acc_x`. Each head has its own logarithmic color scale.}}

> Some attention heads focus on local keys and periodic patterns in the input

---

# Looking into attention (2)

@img[height=290px, center]{img/classif/har-attention-key-heads.svg}

@tiny{@muted{Last row: CLS reads tokens. Last column: queries read CLS. Independent log scales.}}

> Other heads favor key positions shared across queries

---

# Follow one query back onto the raw signal

@img[height=310px, center]{img/classif/har-attention-query-routing.svg}

@tiny{@muted{Outline: steepest-slope query patch. Row-centered log weights minus the training mean. Red / blue: more / less relative preference than that position baseline. Separate head scales.}}

---

# The last block is not automatically the best feature

@cols[1.1fr 1fr]{
  @img[width=100%]{img/classif/har-mantis-accuracy-over-depth.svg}
}{
  @tiny{
  <a href="https://arxiv.org/abs/2510.26777v1"><img src="img/classif/paper-auer-title.png" style="border: 1px solid var(--tm-rule); margin: 0; width: 95%; display: block;"></a>

  Auer et al., 2025: combine forecasting layers

  <a href="https://arxiv.org/abs/2506.08641v3"><img src="img/classif/paper-roschmann-title.png" style="border: 1px solid var(--tm-rule); margin: .4em 0 0; width: 95%; display: block;"></a>

  Roschmann et al., 2025: intermediate ViT layers

  <a href="https://arxiv.org/abs/2611.11531v1"><img src="img/classif/paper-odonnat-title.png" style="border: 1px solid var(--tm-rule); margin: .4em 0 0; width: 95%; display: block;"></a>

  Odonnat et al., 2026: layers and modules
  }
}

<p class="sources">Forecasting layers @cite{auer2025} · ViT layers @cite{roschmann} · Layers and modules @cite{odonnat}</p>

> Choosing the right layer matters!

---

<!-- .slide: class="fig-mid" -->

# From raw samples to the strongest observed Mantis features

@svg[steps=mantis-s2|mantis-s3|mantis-s4|mantis-s5]{img/classif/mantis-stages.svg}

@tiny{@muted{360 probe-training / 240 test windows; nine channels.}}

@uncover<5->{
> All parts of the model contribute to the final performance.
}
