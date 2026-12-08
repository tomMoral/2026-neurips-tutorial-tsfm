@section{Classification appendix}{More Mantis and TimeEE diagnostics on HAR}

--

# Feature quality depends on layer and module

@img[height=300px, center]{img/classif/har-mantis-module-probes.svg}

@tiny{@muted{rc1 / rc2: residual sums. act: SwiGLU. Same 360 training / 240 held-out windows.}}

> Layer and module both matter. Validate the choice on separate data.

--

# TimeEE transformer backbone

@svg{img/classif/timee-backbone.svg}

<div style="text-align: center;">

**Two axes of context:** tokens within a recording, then recordings at a token index.

</div>

> TimeEE first builds within-series features, then compares support and query recordings.

--

# TimeEE detail: normalization before patch projection

@img[height=200px, center]{img/classif/har-timee-tokenization.svg}

$$z(t)=\operatorname{asinh}\!\left(\frac{x(t)-\mu_x}{\sigma_x}\right), \qquad \widetilde z(t)=\frac{z(t)-\mu_S(t)}{\sigma_S(t)}$$

> The support reference is computed at each time index, across all 60 support recordings.

--

# TimeEE detail: raw patch and series statistics

@img[height=300px, center]{img/classif/har-timee-statistics.svg}

> Raw statistics are transformed and projected before being added to each patch token.

--

# TimeEE detail: checking one token coordinate

@img[height=320px, center]{img/classif/har-timee-worked-patch.svg}

> All 128 projection sums are checked against the actual query token.

--

# Where do label embeddings change query geometry?

@img[height=340px, center]{img/classif/har-timee-label-feature-tsne.svg}

@tiny{@muted{240 held-out queries. Zero one support-label vector at a time, leave the other intact. Δ: RMS distance change / RMS native distances. Joint t-SNE within each row. Effects first appear after cross-series attention and ICL block 1, respectively.}}

--

# TimeEE: cross-series attention across all heads

@img[width=100%, center]{img/classif/har-timee-cross-series-heads.svg}

@tiny{@muted{Block 1. One WALKING query, 60 supports (10 per class) and self. Rows: separate CLS or patch positions. Independent log scales. Routing is not class evidence.}}

> At each token position, the query reads support series and itself.

--

# TimeEE: attention rollout across five blocks

@img[width=100%, center]{img/classif/har-timee-attention-rollout.svg}

@tiny{@muted{Same WALKING query. Right: 60 supports and self, at each token position. Separate rollouts: average heads, add identity and normalize at each block.}}

> Approximate routing only: rollout omits value projections, MLPs and normalization.

--

# TimeEE compression: one head routes nearly uniformly here

@img[height=230px, center]{img/classif/har-timee-compression.svg}

@tiny{@muted{Same WALKING query, slot 0, head 1. Dashed line = uniform routing over eight patches. The four slots have nearly identical routing rows in this head for this query.}}

> This diagnostic does not establish distinct slot roles or a benefit over mean pooling.

--

# TimeEE detail: ICL attention is not a class vote

@img[height=250px, center]{img/classif/har-timee-icl-decoder.svg}

@tiny{@muted{Left: routing summed over 10 supports per class (self: one recording). Further ICL, value/residual processing and the decoder precede the final softmax.}}

> Largest routing mass: upstairs. Prediction: walking. Attention is not a class vote.

--

# TimeEE detail: where is activity linearly readable?

@img[height=300px, center]{img/classif/har-timee-stage-probes.svg}

@tiny{**External probes: 60 + 360 = 420 labels. Native decoder: 60 only.** @muted{Early: 128D patch mean, later: 512D summaries. Same 240 test windows.}}

> Linear readability is not module importance. Label budgets differ.
