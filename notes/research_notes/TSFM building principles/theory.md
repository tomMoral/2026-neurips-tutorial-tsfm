# Theory behind the principles for building forecasting TSFMs

Scope: theoretical results that explain or question the mainstream TSFM recipe
(synthetic prior, in-context forecasting, direct decoding of the horizon, masked
objectives, instance normalization, scaling, quantile head with pinball loss).

Tags. [preprint] means not peer reviewed as far as checked. [check] means the
claim comes from prior knowledge or a secondary summary and was not verified
against the paper during this session. Every bullet under "Inferences" is our
reasoning, not a result from the literature. In particular, almost no theorem
below is about a real TSFM (Chronos-2, TimesFM, TiRex...). The link to TSFMs is
an inference unless stated otherwise. The only exceptions found are Wu et al.
2025 (MOIRAI) and Zhou et al. 2025 (AR(p) in-context forecasting).

## 1. Prior-fitted networks as approximate Bayesian inference

### Takeaway
It is proven that the PFN objective (cross-entropy on datasets sampled from the
prior) is, up to a constant, the expected KL divergence to the prior's posterior
predictive distribution (PPD), so its minimizer over an unrestricted model class
is the PPD. Everything else is weaker: the network only approximates the PPD,
the PPD is only as good as the prior, and behavior outside the prior's support
is an empirical question with recent theory splitting the error into prior,
context and amortization terms.

### Cited Findings
- Müller et al. (ICLR 2022) introduce PFNs. The training loss is the expected
  negative log-likelihood of held-out points given a prior-sampled context, and
  they show it equals the expected KL divergence between the true PPD and the
  model, plus a constant, so minimizing it approximates the PPD. arXiv:2112.10510
  [check: statement known from the paper, restated in the position paper below]
  — [Müller et al. 2022](https://arxiv.org/abs/2112.10510)
- The 2025 position paper by the same group restates the loss as "the
  KL-divergence to the true PPD across datasets in the prior" plus a constant and
  says minimization "approximates" the PPD. [preprint] — [Müller, Reuter,
  Hollmann, Rügamer, Hutter 2025, arXiv:2505.23947](https://arxiv.org/html/2505.23947v1)
- The same paper states that PFNs "approximate Bayesian prediction, which
  fundamentally requires the dataset to have support in the prior", that they
  "sometimes can ... generalize beyond the prior's support" (citing TabPFN), and
  that they "might yield poor approximations even within the support". It gives a
  concrete failure where the transformer would need to count repeated examples,
  and calls the conditions for failure an open challenge. It also notes that
  "larger datasets generally diminish the influence of the prior". [preprint] —
  [arXiv:2505.23947](https://arxiv.org/html/2505.23947v1)
- Nagler (ICML 2023) gives a frequentist account: a PFN is a pre-tuned but
  untrained predictor. Its variance vanishes when its sensitivity to individual
  context samples vanishes, which the transformer architecture ensures. Its bias
  vanishes only if the predictor is localized around the test point, which the
  standard architecture does not ensure. This is the explanation offered for why
  PFNs improve on contexts larger than those seen in pretraining. —
  [Nagler 2023, arXiv:2305.11097](https://arxiv.org/abs/2305.11097)
- Nagler also notes that the model class will normally be misspecified, so the
  best reachable network is the KL-optimal one in that class, not the PPD itself.
  — [arXiv:2305.11097](https://arxiv.org/pdf/2305.11097)
- Hülskamp, Kobialka, Sommer, Nagler, Rügamer (Oct 2026) decompose PFN deployment
  error into prior error, context error and amortization error, and measure the
  last against a reference PPD under a realistic prior. They report that PFNs
  "generally recover the targeted PPD very well", that some amortization error
  persists "especially in rare settings", and they study TabICLv2-size models.
  [preprint] — [arXiv:2610.13764](https://arxiv.org/abs/2610.13764)
- A search summary of the same paper describes a "coverage" term (prior
  misspecification, KL to the best expressible task, on conditionals of Y given
  X) and an "off-support" term that can be negative, i.e. generalization beyond
  the prior. [preprint][check: not in the abstract, verify in full text] —
  [arXiv:2610.13764](https://arxiv.org/pdf/2610.13764)
- Kobialka, Hülskamp, Nagler, Rügamer (Oct 2026) show that common PFN priors are
  non-separable (feature distribution and label mechanism are dependent). So
  pretraining targets a predictive whose task posterior conditions on the query
  features too, not only on the labeled context. The gap vanishes under posterior
  concentration. Under misspecification, non-separability can improve feature fit
  at the cost of conditional label fit (stated as a possibility, not a measured
  harm). The same dependence lets a PFN use unlabeled data (SemiTabICL beats a
  matched supervised baseline). [preprint] —
  [arXiv:2610.14989](https://arxiv.org/abs/2610.14989)
- For causal PFNs, a prior that puts mass on SCMs violating identifiability gives
  a necessarily misspecified interventional predictive that stays inconsistent
  even with infinite data. [preprint] —
  [arXiv:2506.10914](https://arxiv.org/abs/2506.10914)
- Time series PFNs: ForecastPFN (Dooley et al., NeurIPS 2023, arXiv:2311.01933)
  is trained only on synthetic series (trend, seasonality, noise) and TabPFN-TS
  (Hoo et al., arXiv:2501.02945) forecasts with TabPFN on calendar features.
  Neither contributes theory beyond the Müller et al. argument. [check: ids from
  memory] — [ForecastPFN](https://arxiv.org/abs/2311.01933);
  [TabPFN-TS](https://arxiv.org/abs/2501.02945)

### Inferences
- What a synthetic prior can teach, provably: the Bayes-optimal predictive for
  data drawn from that prior, approximately. What it cannot teach, provably:
  anything about data outside its support. Transfer to real series rests on
  empirical evidence and on the possibly negative off-support term, not on a
  theorem.
- For the time series case the prior is over series and covariates, and the
  context is a window of the same series. The i.i.d. exchangeable context of the
  PFN theory does not hold. The KL identity still holds for any prior over
  (context, target) pairs, so the "approximate PPD" reading carries over. Nagler's
  variance argument relies on per-sample sensitivity and has no proven analogue
  for dependent data. This is our inference.
- TabICL, trained only on a synthetic DAG prior, is a direct instance: its
  forecasting quality on real calendar features is a statement about how much of
  real series falls inside (or near) the DAG prior's support. The 2026 Nagler
  group papers are the right tools to argue this on a slide, and one of them
  already evaluates TabICLv2-scale models.
- The non-separability result is relevant to SCM priors with covariates: in a DAG
  prior, the covariate distribution and the target mechanism are generated
  jointly, so the network may learn to infer the mechanism from the covariates
  themselves. This can help (unlabeled future covariates are informative) or hurt
  under misspecification.
- Mixing real corpora with synthetic data, as all mainstream TSFMs do, is outside
  the PFN theory: the implicit prior becomes a mixture with an empirical
  component, and no result says what posterior that defines.

### Gaps
- No theorem found on PFNs for dependent (time series) contexts, nor on SCM/DAG
  priors over multivariate series specifically.
- No quantitative result on how far outside the prior PFNs extrapolate. The
  off-support term of arXiv:2610.13764 needs to be read in the full text.
- Hollmann et al. TabPFN (arXiv:2207.01848, Nature 2025) evidence on beyond-prior
  generalization not re-read here.

## 2. In-context learning for regression and time series

### Takeaway
For linear regression in context, it is proven (for linear or stylized
transformers) that trained models implement one or a few steps of
(preconditioned) gradient descent or ridge regression, and that Bayes-optimal
behavior depends on task diversity. For autoregressive data there is a small
recent theory: one-layer linear transformers learn an in-context AR estimator,
transformers can fit AR models by in-context gradient descent (including a
MOIRAI analysis), and linear self-attention cannot beat the best linear
predictor on AR(p) data while rolled-out predictions collapse to the mean.

### Cited Findings
- Garg et al. (NeurIPS 2022) show empirically that transformers trained on
  linear-regression prompts match least squares, and also learn sparse linear
  functions, decision trees and two-layer nets in context.
  [check] — [arXiv:2208.01066](https://arxiv.org/abs/2208.01066)
- Akyürek et al. (ICLR 2023) prove transformers can implement gradient descent
  and closed-form ridge regression, and find trained models transition between
  GD, ridge and least squares with depth and width. [check] —
  [arXiv:2211.15661](https://arxiv.org/abs/2211.15661)
- von Oswald et al. (ICML 2023) construct a linear self-attention layer equal to
  one GD step on in-context least squares and show trained models match it.
  [check] — [arXiv:2212.07677](https://arxiv.org/abs/2212.07677)
- Ahn et al. (NeurIPS 2023) prove that the global optimum of one-layer linear
  attention is one step of preconditioned GD, and that multi-layer versions
  implement preconditioned GD steps. [check] —
  [arXiv:2306.00297](https://arxiv.org/abs/2306.00297)
- Zhang, Frei, Bartlett (JMLR 2024) prove gradient flow on one-layer linear
  attention converges to a model that predicts like least squares and analyze
  its robustness to distribution shift of the prompt. [check] —
  [arXiv:2306.09927](https://arxiv.org/abs/2306.09927)
- Bai et al. (NeurIPS 2023) show transformers can implement a broad set of
  in-context algorithms and select among them ("in-context algorithm
  selection"), approaching Bayes-optimal predictors on mixtures. [check] —
  [arXiv:2306.04637](https://arxiv.org/abs/2306.04637)
- Raventós et al. (NeurIPS 2023): with low pretraining task diversity the
  transformer behaves like the Bayes estimator for the (finite) pretraining
  task prior. Above a diversity threshold it behaves like ridge regression with
  the Gaussian prior and solves unseen tasks, i.e. it departs from the Bayes
  predictor of its pretraining distribution. [check] —
  [arXiv:2306.15063](https://arxiv.org/abs/2306.15063)
- Xie et al. (ICLR 2022) frame ICL as implicit Bayesian inference over a latent
  concept, under an HMM-mixture pretraining distribution. [check] —
  [arXiv:2111.02080](https://arxiv.org/abs/2111.02080)
- Falck et al. (ICML 2024) test the martingale property that a Bayesian
  predictive must satisfy and find LLMs violate it, so ICL in LLMs is not
  Bayesian in that sense. [check] — [arXiv:2406.00793](https://arxiv.org/abs/2406.00793)
- Sander et al. (ICML 2024), "How do Transformers perform In-Context
  Autoregressive Learning?": trained on sequences x_{t+1} = W x_t with a
  context-specific W, a one-layer linear transformer learns to estimate W from
  context and then predict, implementing one GD step on an inner least-squares
  objective (results for commuting/orthogonal W). [check: theorem details] —
  [arXiv:2402.05787](https://arxiv.org/abs/2402.05787)
- Wu, He, Cao, Fan, Liu (2025) prove that some transformers fit an
  autoregressive model to a univariate input series by in-context gradient
  descent, that MOIRAI can fit AR models with an arbitrary number of covariates,
  and bound pretraining generalization under Dobrushin's condition (weak
  dependence). [preprint; an ICLR 2026 follow-up on MOIRAI is reported in a
  secondary note, check] — [arXiv:2502.03383](https://arxiv.org/abs/2502.03383);
  [paper note](https://en.papernotes.org/ICLR2026/time_series/understanding_transformers_for_time_series_forecasting_a_case_study_on_moirai/)
- Zhou, Wang, Goel, Zhang (Oct 2025), "Why Do Transformers Fail to Forecast Time
  Series In-Context?": under AR(p) data, (1) linear self-attention cannot reach
  lower expected MSE than classical linear predictors for in-context
  forecasting, (2) it recovers the optimal linear predictor as context length
  goes to infinity, (3) under chain-of-thought style (recursive) inference,
  predictions collapse to the mean exponentially fast. [preprint] —
  [arXiv:2510.09776](https://arxiv.org/abs/2510.09776)
- Regime change as ICL: transformers can approximate a Bayesian model-averaged
  predictor over change points, and encoding change-point information in
  positions helps. [preprint][check: from search summary] —
  [arXiv:2604.16988](https://arxiv.org/pdf/2604.16988)
- Filtering: transformers can represent a Kalman filter (Goel & Bartlett 2023,
  arXiv:2312.06937) and learn near-optimal filtering for unknown linear systems
  (Du et al. 2023, arXiv:2308.08536). Cole et al. 2025 (arXiv:2502.08136) give
  error bounds and depth separation for ICL of linear dynamical systems. [check:
  all from memory] — [Goel & Bartlett](https://arxiv.org/abs/2312.06937);
  [Du et al.](https://arxiv.org/abs/2308.08536);
  [Cole et al.](https://arxiv.org/abs/2502.08136)

### Inferences
- The mechanism story "zero-shot forecasting = fitting a local model in context"
  is supported by proofs only for linear (AR, linear dynamical) data and
  simplified architectures. Extending it to Chronos-2 or TimesFM is inference.
- Zhou et al. give a precise reason why a TSFM must be nonlinear (or use
  nonlinear features) to beat a linear AR baseline on linear data: it cannot.
  Gains of TSFMs over linear baselines must come from non-linear structure,
  priors over many series, or covariates, not from better in-context AR fitting.
- Raventós et al. is the bridge to section 1: with a diverse enough prior, the
  model stops being Bayes-optimal for its training prior and becomes a generic
  estimator. This is one candidate explanation for generalization beyond a
  synthetic prior, but it is proven only for linear regression.

### Gaps
- No result found on ICL with covariates known in the future, or on cross-series
  (multivariate) attention beyond the MOIRAI analysis.
- No theory found linking patching to ICL efficiency.

## 3. Direct vs recursive multi-step forecasting

### Takeaway
Classical theory does not say direct always wins. It says the choice is a
bias/variance trade-off: recursive (iterated) forecasts are efficient when the
one-step model is well specified, direct forecasts are robust to
misspecification of the dynamics. Since a TSFM is by construction misspecified
for any given series, the classical results support direct decoding as the
robust choice, and the recent ICL result of exponential collapse to the mean
under rollout adds a second argument. That link is our inference.

### Cited Findings
- Chevillon (2007) surveys direct multi-step estimation: direct methods help
  mainly under model misspecification (unmodelled breaks, unit roots, omitted
  dynamics) and in small samples with non-stationarity, while iterated methods
  are more efficient for a correctly specified model. [check: from memory] —
  [Chevillon 2007, J. Economic Surveys 21(4), doi:10.1111/j.1467-6419.2007.00518.x](https://doi.org/10.1111/j.1467-6419.2007.00518.x)
- Marcellino, Stock, Watson (2006) compare iterated and direct AR forecasts on
  170 US macro series and find iterated forecasts typically better, especially
  with long lag lengths and long horizons, direct being preferable only when the
  one-step model is badly misspecified. [check: from memory] —
  [J. Econometrics 135, doi:10.1016/j.jeconom.2005.07.020](https://doi.org/10.1016/j.jeconom.2005.07.020)
- Ben Taieb et al. (2012) compare recursive, direct, DirRec, MIMO and DIRMO
  strategies on NN5 and find multiple-output (MIMO-type) strategies best.
  [check: from memory] — [Expert Systems with Applications 39(8),
  doi:10.1016/j.eswa.2012.01.039](https://doi.org/10.1016/j.eswa.2012.01.039)
- Ben Taieb and Atiya (2016) derive the bias and variance of multi-step
  strategies and study them by Monte Carlo as functions of horizon and series
  length, concluding the best strategy depends on the bias/variance trade-off. —
  [IEEE TNNLS 27(1), doi:10.1109/TNNLS.2015.2411629](https://orbi.umons.ac.be/bitstream/20.500.12907/43363/1/2016_ieeetnnls_biasvar.pdf)
- Green et al. (2025) revisit the rule of thumb "recursive = high bias, low
  variance, direct = the reverse". For linear predictors the structural gap
  between the two is identically zero. For nonlinear predictors, composition
  increases expressivity. Recursive estimation variance at horizon h equals the
  one-step variance times a Jacobian amplification factor. Recursive can have
  both lower bias and higher variance than direct. [preprint, workshop] —
  [arXiv:2511.11461](https://arxiv.org/abs/2511.11461)
- Under AR(p) data, recursive (chain-of-thought style) in-context forecasting
  with linear self-attention collapses to the mean exponentially fast. [preprint]
  — [Zhou et al. 2025, arXiv:2510.09776](https://arxiv.org/abs/2510.09776)
- Exposure bias: a model trained with teacher forcing sees its own outputs only
  at inference (Bengio et al. 2015, scheduled sampling, arXiv:1506.03099), and
  teacher-forced next-token training can fail to learn some tasks at all
  (Bachmann & Nagarajan, ICML 2024, arXiv:2403.06963). [check: from memory] —
  [Bengio et al.](https://arxiv.org/abs/1506.03099);
  [Bachmann & Nagarajan](https://arxiv.org/abs/2403.06963)
- In deep forecasting, DLinear's authors attribute part of the transformer
  failures to iterated multi-step (IMS) error accumulation and advocate direct
  multi-step (DMS) output. [check] — [Zeng et al., AAAI 2023,
  arXiv:2205.13504](https://arxiv.org/abs/2205.13504)

### Inferences
- A TSFM's one-step model is misspecified on every real series it meets zero
  shot. Chevillon's and Marcellino-Stock-Watson's results then point to direct
  (or multi-output) prediction as the robust choice. Masked placeholder tokens
  decoded in one pass are the MIMO strategy of Ben Taieb et al. 2012 in
  transformer form.
- Direct decoding with a quantile head also avoids the problem that recursive
  rollout of a probabilistic model needs sampling paths, while quantiles of a
  one-step model cannot simply be fed back.
- Counter-evidence to keep on the slide: Marcellino et al. found iterated better
  on macro data, and Green et al. show recursive can have lower bias for
  nonlinear models. The claim "direct beats recursive" is a robustness argument
  under misspecification, not a theorem. Our patch-size study (2611.02750:
  best patch size depends on backbone and horizon) fits the horizon-dependent
  trade-off picture but does not test it.

### Gaps
- No theory found specific to "patch-level recursive + within-patch direct"
  hybrids (e.g. TimesFM's output patch longer than input patch), although this
  is what many TSFMs do.

## 4. Masked prediction vs next-token prediction

### Takeaway
Theory of masked prediction says what is identifiable or learnable from the
pretext task depends on how much and what is masked: masking ratio and patch size
select the level of latent structure learned (MAE theory), and the number of
masked tokens decides parameter identifiability in HMMs. No theorem found
compares masked and next-token objectives for forecasting, or analyzes
contiguous-block masking of the horizon.

### Cited Findings
- Kong et al. (CVPR 2023) model data with a hierarchical latent variable model
  and prove MAE identifies a subset of latents. Extreme masking ratios push the
  representation toward low-level information, moderate-to-aggressive ratios
  toward high-level information, and larger patches toward higher-level
  representations. — [arXiv:2306.04898](https://arxiv.org/abs/2306.04898v1)
- A 2025 linear MAE analysis shows masking ratio and patch size select short- vs
  long-range correlations. [preprint][check: from search summary] —
  [arXiv:2508.15404](https://arxiv.org/html/2508.15404v1)
- Liu, Hsu, Ravikumar, Risteski (NeurIPS 2022): for HMMs, the optimal predictor of
  a pairwise masked task does not identify parameters (rotation ambiguity), the
  triplet task does (Kruskal uniqueness), and pairwise suffices for Gaussian
  HMMs. Identifiability depends on the data model and the number of tokens
  predicted. — [arXiv:2202.09305](https://arxiv.org/abs/2202.09305)
- Lee, Lei, Saunshi, Zhuo (NeurIPS 2021) prove that reconstruction pretext tasks
  yield representations on which a linear head solves downstream tasks, under
  approximate conditional independence of input and target given the label.
  [check: from memory] — [arXiv:2008.01064](https://arxiv.org/abs/2008.01064)
- Saunshi, Malladi, Arora (ICLR 2021) explain why next-token language modeling
  helps downstream tasks that are natural continuations. [check] —
  [arXiv:2010.03648](https://arxiv.org/abs/2010.03648)
- Empirically, UL2 mixes span corruption (contiguous masks) with prefix LM and
  finds the mixture better than either. [check] — [Tay et al.,
  arXiv:2205.05131](https://arxiv.org/abs/2205.05131)

### Inferences
- In forecasting the pretext task is the downstream task: masking the contiguous
  horizon trains exactly the conditional the model is used for. This removes the
  representation-transfer question that the SSL theory above addresses. What
  remains is a sample-efficiency question (does masking random interior patches
  add useful training signal), and no theory addresses it.
- The MAE result that patch size selects the level of latents is consistent with
  our patch-size study finding that the best patch size depends on backbone and
  horizon. It is an analogy (images, reconstruction), not evidence.
- The HMM identifiability result suggests that predicting several future tokens
  jointly is more informative than one-step prediction for latent-state models.
  This is a possible theoretical argument for multi-patch horizon masking, but
  it is ours.

### Gaps
- No theory found on contiguous-block or horizon masking for time series, nor on
  any-horizon training.

## 5. Normalization and non-stationarity

### Takeaway
Instance normalization (RevIN, mean scaling, arcsinh) rests on a moment-matching
argument and empirical results, not on a theorem. It removes shifts in per-window
mean and scale, and is known to fail with outliers, heavy tails and shifts inside
the window. A formal theory of why per-series normalization makes one network
transferable across series was not found.

### Cited Findings
- RevIN (Kim et al., ICLR 2022) normalizes each input instance by its mean and
  variance and reverses it on the output, and shows empirically that this reduces
  the train/test distribution discrepancy. —
  [OpenReview](https://openreview.net/references/pdf?id=HNn7cRThW5)
- Its analysis treats shift as differences in mean or variance between training
  and test instances. [check: from secondary summary] —
  [chapterpal summary](https://www.chapterpal.com/s/svpkcvt9/reversible-instance-normalization-for-accurate-time-series-forecasting-against-distribution-shift)
- Non-stationary Transformers (Liu et al., NeurIPS 2022) argue that full
  stationarization removes information ("over-stationarization") and re-inject
  the statistics into attention. [check: from memory] —
  [arXiv:2205.14415](https://arxiv.org/abs/2205.14415)
- RevIN statistics are non-robust and outlier-sensitive, with large MSE increases
  for DLinear+RevIN in failure cases. [preprint] —
  [arXiv:2510.04667](https://www.arxiv.org/pdf/2510.04667)
- An affine map cannot reshape a distribution, so heavy tails and skew persist
  after RevIN. NoRIN proposes a Johnson S_U based nonlinear alternative.
  [preprint] — [arXiv:2605.10823](https://arxiv.org/abs/2605.10823)
- One set of statistics per instance misses shifts within the window, which
  motivates point-level normalization. [preprint] —
  [arXiv:2510.08657](https://arxiv.org/abs/2510.08657)
- IN-Flow learns the normalization as an invertible flow, bi-level optimized with
  the forecaster. [preprint] — [arXiv:2401.16777](https://arxiv.org/abs/2401.16777)

### Inferences
- For a TSFM, normalization does more than handle shift within one dataset: it
  maps series of arbitrary units onto a common scale so that one prior over
  shapes can be shared. This is a symmetry (scale and location equivariance)
  argument, and it is ours. Arcsinh compresses heavy tails, which is the gap
  NoRIN points out for affine maps.
- Per-series scaling with window statistics makes the forecast depend on the
  context window's level, which is wrong under level shifts inside the context.
  This is exactly the failure the inner-instance paper documents.

### Gaps
- No theorem found on instance normalization and generalization or calibration
  of probabilistic forecasts.

## 6. Scaling laws for TSFMs

### Takeaway
Power-law scaling in parameters, data and compute holds empirically for TSFMs,
including out of distribution, but with TS-specific factors: lookback length,
granularity and pretraining diversity. Context gains saturate. The evidence is
empirical and fitted on a few model families. Shi et al. give a theory for the
lookback horizon.

### Cited Findings
- Edwards et al. (2024) report power-law scaling in parameters, data and compute
  for decoder-only time series transformers, over five orders of magnitude.
  [preprint][check: from memory] — [arXiv:2405.13867](https://arxiv.org/abs/2405.13867)
- Shi, Ma, Ma, Li (NeurIPS 2024) propose a scaling theory for forecasting that
  includes dataset size, model complexity, granularity and lookback horizon, to
  explain why more capable models do not always win and why longer inputs can
  hurt. — [arXiv:2405.15124](https://arxiv.org/abs/2405.15124). The result that
  the optimal lookback grows with the amount of training data is from memory
  [check].
- Yao et al. (ICLR 2025) study encoder-only and decoder-only transformers (Moirai,
  Chronos style) across parameters, compute and data. Log-likelihood loss scales
  similarly in and out of distribution. Encoder-only scales better OOD, and the
  architectural enhancements of two recent TSFMs help in distribution but hurt OOD
  scalability. — [arXiv:2410.12360](https://arxiv.org/abs/2410.12360)
- Dai et al. (Oct 2026) fit a five-parameter law on 18,768 cells (21
  checkpoints, 23 dataset-frequency tasks, 6 domains). Capacity gains grow with
  history length, context gains diminish toward saturation, and horizon acts as a
  common shift. The law, fitted without Toto 2.0, predicts its capacity curves
  with MAPE 1.09% (input 2048) and 1.50% (4096). They argue full-shot models store
  history in weights while frozen TSFMs use it through activations. [preprint] —
  [arXiv:2610.05269](https://arxiv.org/abs/2610.05269)
- A practitioner review reports that scaling holds cleanly mainly when
  pretraining diversity is high, and cites a skeptical 2026 reply. [blog, check] —
  [TSFM.ai](https://tsfm.ai/blog/tsfm-scaling-laws-2026)
- Inference-time scaling via diversified sampling. [preprint][check] —
  [arXiv:2601.17376](https://arxiv.org/pdf/2601.17376)

### Inferences
- Real data scarcity (the brief's hypothesis) makes the data axis the binding
  one. Synthetic data is the field's answer, but no scaling law found separates
  real and synthetic tokens.
- The Dai et al. result that context gains saturate is consistent with the
  in-context AR theory (section 2), where the linear predictor is recovered as
  context grows and the residual error is irreducible.

### Gaps
- No scaling law with synthetic vs real data mixtures, nor with covariates.
- The functional form of the Dai et al. law was not read.

## 7. Pinball loss, quantile regression and CRPS

### Takeaway
This is the most solid theory in the recipe. The pinball (quantile) loss is a
consistent scoring function for the quantile, the CRPS equals an integral of
pinball losses over all levels, so a quantile head trained on a grid of levels
minimizes a discretized CRPS, and the weighted interval score used in
benchmarks approximates CRPS.

### Cited Findings
- Gneiting and Raftery (2007) define strictly proper scoring rules, show CRPS is
  strictly proper for distributions with finite first moment, and give the
  quantile score as proper for quantile forecasts. [check: from memory] —
  [JASA 102(477), doi:10.1198/016214506000001437](https://doi.org/10.1198/016214506000001437)
- Gneiting (2011) characterizes the consistent scoring functions for quantiles
  (generalized piecewise linear, of which pinball is the canonical one). [check] —
  [IJF 27(2), doi:10.1016/j.ijforecast.2009.12.015](https://doi.org/10.1016/j.ijforecast.2009.12.015)
- CRPS(F, y) = 2 ∫_0^1 QS_τ(F^{-1}(τ), y) dτ, with QS_τ the pinball loss
  (Laio & Tamea 2007, Gneiting & Ranjan 2011). [check: from memory] —
  [Gneiting & Ranjan, JBES 29(3), doi:10.1198/jbes.2010.08110](https://doi.org/10.1198/jbes.2010.08110);
  [Laio & Tamea, HESS 11, doi:10.5194/hess-11-1267-2007](https://doi.org/10.5194/hess-11-1267-2007)
- The weighted interval score built from K central intervals approximates CRPS
  as K grows. [check] — [Bracher et al., PLoS Comp Bio 2021,
  doi:10.1371/journal.pcbi.1008618](https://doi.org/10.1371/journal.pcbi.1008618)
- Independent quantile heads can cross. Monotone rearrangement fixes this and
  never increases the loss. [check] — [Chernozhukov, Fernández-Val, Galichon,
  Econometrica 2010, doi:10.3982/ECTA7880](https://doi.org/10.3982/ECTA7880)

### Inferences
- Training on a fixed grid (e.g. 9 or 21 levels) gives a Riemann-sum CRPS. Tails
  beyond the extreme levels are not trained, which matters for decisions on rare
  events.
- Pinball loss is proper per level and per time step. It says nothing about the
  joint distribution over the horizon, so a quantile TSFM is calibrated
  marginally at best and cannot produce coherent sample paths without extra
  structure. This is a principled reason why the recipe gives marginal quantiles.

### Gaps
- No result found on the error of the discrete-grid CRPS approximation for the
  grids used by TSFMs.
