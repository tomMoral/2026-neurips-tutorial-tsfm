# Slide plan: time series foundation models (long version)

Opening slides of the NeurIPS Paris tutorial. They set up the three parts
(forecasting, Mantis classification, EEG FM), then present the principles
that became mainstream for building a forecasting foundation model, and what
differs from language and vision. This is the long version, meant to be
trimmed. The literature behind Acts 3 to 8 is in `notes/REVIEW.md`.

Build: the deck goes in the `presentations` repo (`~/workspace/presentations`,
github.com/tomMoral/presentations, private) as `topics/tsfm-tutorial/`, with
reveal.js and the `tm` layer. Copy the layout of `topics/benchopt/`: one
`parts/*.md` per act, images in `img/`, `refs.bib`. The presentation skill
(`reveal_tm.md`) has the commands, the style and the PDF export. Figures are
matplotlib SVGs made by scripts in `img/` (no TikZ), diagrams use
`<tm-flow>` or SVG.

Conventions for the deck:

- Every frame title is a claim, not a topic.
- Each design decision gets the same layout. Left: what the choice is, with a
  small diagram. Right: one row per model, taken from `notes/model_cards.md`.
  Bottom: a `>` takeaway with what it changes in practice, backed by a
  notebook result when we have one.
- Notebook results are the 2025 Sébastopol runs (hourly, MASE unless stated).
  Each one points to the notebook section that reproduces it.
- Paris thread: t0 (The Forecasting Company), Timestral (Mistral), TabICL and
  Mantis (Inria). Flag them with a small Paris marker in the tables.

Rough size: about 43 slides, 40 to 50 min if presented in full. The trimming
notes at the end say what to cut for a 15 min and a 25 min version.

## Act 0. Opening (2 slides)

1. **Title.** Time series foundation models, from Paris bikes to EEG.
   Speakers, affiliations, repo QR code and Colab badge.
2. **One morning, three tasks, one family of models.** Map of the tutorial:
   forecasting (bike counts), classification (Mantis), EEG foundation model.
   Show the three datasets side by side as small plots.

## Act 1. What a time series is (7 slides)

3. **A time series is a set of values indexed by time, and the order carries
   the information.** Definition `y_t, t = 1..T`, sampling frequency, and the
   counterexample: shuffling rows of a table loses nothing, shuffling a series
   destroys it. Figure: Sébastopol counter, one week, original against
   shuffled.
4. **Time series are everywhere, at every scale of time.** Grid of examples
   with their frequency: EEG (ms), bike counts (hour), electricity (15 min),
   sales (day), CO2 (month), variable stars (irregular). Point: frequency
   ranges over 10 orders of magnitude.
5. **Real series stack several seasonalities on top of a trend.** Sébastopol
   decomposed: daily cycle, weekly cycle, yearly cycle, Covid break in 2020.
   Figure: four panels zooming from one day to five years.
6. **Real series are not stationary.** Level shifts (Covid, new bike lanes),
   changing variance, holidays. Figure: monthly mean and std of Sébastopol,
   2020 to 2025.
7. **Real series are messy: gaps, outliers, and counting artefacts.** Missing
   days of a counter, zero runs from a broken sensor, DST hours (23 or 25 h).
   Figure: the panel of 2025 counters as a heatmap of missing values.
8. **A series rarely comes alone.** Three structures: several channels of one
   system (both directions of a counter, EEG electrodes), covariates that drive
   it (weather, holidays), and many related series (all Paris counters).
   Diagram: one target, its channels, its covariates, its siblings.
9. **Covariates differ by what we know when we forecast.** Static (location),
   past-only (observed weather), known in the future (calendar, holidays,
   weather forecasts). Timeline diagram with the forecast origin. This
   vocabulary is reused in Act 4.

## Act 2. Setups and tasks (9 slides)

10. **The same data supports many tasks.** Overview table: forecasting,
    classification, regression, anomaly detection, imputation, clustering,
    with input, output and an example for each. Highlight the two covered
    later: forecasting (part 1), classification (parts 2 and 3).
11. **Forecasting predicts the future from the past, up to a horizon.**
    Context, origin, horizon, lead time. Figure: one forecast on Sébastopol
    with its context and horizon shaded.
12. **A point forecast hides the uncertainty, so we predict distributions.**
    Median, quantiles, prediction interval, sample paths. Figure: fan chart
    with the 10, 50 and 90% quantiles.
13. **Forecasting setups multiply: univariate, multivariate, with covariates,
    across many series.** 2×2 grid of the setups with the bike example of each.
    Notebook sections 4, 7, 8 to 10.
14. **Local models fit each series, global models learn across series.**
    ARIMA and ETS against one model trained on a panel. A foundation model is
    a global model trained on a very wide panel. Sets up Act 3.
15. **Classification assigns a label to a whole series.** Examples: activity
    from accelerometers, sleep stage from EEG, star type from light curves.
    Pointer to parts 2 and 3.
16. **Evaluation must respect time.** Random splits leak the future.
    Rolling-origin evaluation with several origins. Figure: the 2025 origins
    of the notebook on a timeline.
17. **Scaled metrics make series comparable.** MASE (error over the seasonal
    naive error), WQL and CRPS for quantiles, coverage of the interval.
    One formula per metric, one line on what it rewards.
18. **Always compare with the seasonal naive baseline.** On Sébastopol the
    seasonal naive gets MASE 1.155 at a 2 week horizon, and the best foundation
    model 0.926. A gain of 20%, not an order of magnitude (notebook §4).

## Act 3. Foundation models, and what forecasting changes (4 slides)

The general intro ends here. From Act 4 on, the deck presents the principles
that became mainstream for building a forecasting foundation model, and says
at each step what differs from language and vision. Evidence and sources for
every claim are in `notes/REVIEW.md` (Section 5 maps it slide by slide). Each
principle is marked as backed by a published ablation or not.

19. **A foundation model is pretrained once on broad data, then reused without
    training.** Pretrain, then zero-shot, fine-tune or in-context learning.
    The pretext task needs no labels: hide part of the data, predict it.
20. **For forecasting, the pretext task is the downstream task.** In language
    and vision, next-token or masked prediction is a proxy. Here, predicting
    the hidden future is what the user asks for. Zero-shot is the default
    use, and the context is the only training set. This is our framing: no
    paper states the contrast, so present it as such.
21. **Time series are harder to pool than text.** No shared vocabulary, any
    unit and scale, any frequency, short series, and little multivariate data
    (fewer than one series in ten has more than one target, t0). Each gap has
    a standard answer: normalization, patches, synthetic data.
22. **Three years of models, one design front.** Timeline from 2023 to 2026,
    Paris models marked. The early models borrowed an LLM as it was (Chronos
    quantizes values into words). The 2026 models that take covariates
    (Chronos-2, TiRex-2, TimesFM 3, Toto 2.0, t0, Timestral) share one
    design, which spread by borrowing between labs. Others still depart from
    it: Moirai 2.0 (univariate, autoregressive), Kairos, Sundial (flow head).

## Act 4. The common architecture (7 slides)

23. **The recipe in one picture.** Pipeline: normalize, patch, embed, alternate
    time and variate attention, masked tokens over the horizon, quantile
    head. Each stage is tagged: ablation-backed (decoding, quantile head,
    variate attention for covariates) or convention (arcsinh, layer ratio).
24. **Normalize each series on its own context, with statistics frozen at
    the forecast origin.** Standardization, most often then arcsinh
    (Chronos-2, TiRex-2, t0, Timestral, Toto 2.0), or iterative RevIN
    (TimesFM 3). No ablation backs arcsinh. Differs from text: the scale is
    information to remove and restore, and the statistics must be causal.
25. **Patches are the tokens: 16 or 32 steps embedded at once, with their
    missing-value mask.** Long contexts become affordable (8192 steps are
    256 tokens). Output patches are often longer than input ones (TimesFM
    1 ablation). Our patch-size study (arXiv 2611.02750): the best size
    depends on the backbone and the horizon, encoders prefer small patches.
26. **The backbone is a transformer over patches, not always causal.**
    Decoder-style for TimesFM 3, t0, Timestral and Toto, bidirectional
    encoder for Chronos-2, recurrent xLSTM for TiRex and TiRex-2 (with
    attention across variates). Sizes from 5M to 2.5B, and size helps much
    less than in LLMs: a 5M Timestral beats a 2.5B Toto on fev-bench.
26a. **Four backbones read the same patches differently** (figure
    `backbones.svg`): decoder, encoder, recurrent, tabular. Then one slide
    each: the next-patch decoder fails at long horizons unless it masks the
    horizon (TiRex: long-horizon CRPS 0.370 against 0.325); encoders fill the
    future in one pass, more accurate but no cache; recurrent models (xLSTM,
    linear RNN TempoPFN, SSM Mamba4Cast) scale linearly with the context;
    off the main road: encoder-decoder, MLP mixers (TTM), tabular learners,
    reprogrammed LLMs. Mixtures of experts scale any family.
26b. **Forecasting models stay a thousand times smaller than LLMs** (figure
    `model_sizes.svg`, against GPT-3, Llama 4 Maverick, GLM-5.1, Muse Spark).
27. **Variate attention pays off through covariates, not joint targets.**
    Layers alternate attention along time and across variates, one variate
    layer every 1 to 11 time layers. TiRex-2 without it loses 18.7 skill
    points on covariate tasks, almost nothing on GIFT-Eval. Forecasting
    several targets jointly gains 0.6 point (Chronos-2, fev-bench).
28. **The horizon is filled in one pass, not token by token.** Masked
    placeholder tokens over the future, direct decoding up to a maximum
    horizon (64 to 1024). Backed by TiRex Table 1, the calibration study
    2510.16060 and notebook §5 (rollout costs accuracy and calibration).
    Counterpoint: Moirai 2.0 made autoregressive decoding work.
29. **The output is a distribution: quantiles trained with the pinball loss.**
    The strongest ablation of any component (Moirai 2.0, largest single
    gain). A grid of pinball losses approximates the CRPS. Limit: marginal
    quantiles per step, no joint sample paths. Differs from text, whose
    output is a softmax over a vocabulary.

## Act 5. Contiguous patch masking (3 slides)

30. **Which mask to train with: the next patch, a random set, or a contiguous
    block.** Next-patch training then rollout loses on long horizons,
    predicting all patches naively loses on short ones (TiRex Table 1).
    Random MAE-style masking (Moment) is a design argument only: no
    head-to-head ablation against contiguous masking exists.
31. **Contiguous patch masking trains every horizon with one model.**
    Introduced by TiRex (arXiv 2505.23719, NeurIPS 2025): spans of
    contiguous patches are blanked, anywhere in the window, and predicted
    from what remains. Only CPM keeps both short and long horizons good
    (CRPS 0.411 against 0.424 and 0.445). Reused by TiRex-2, Toto 2.0, t0
    and TimesFM 3. t0 extrapolates to 3x its trained mask length.
32. **Other roads to one-pass decoding.** Future patches after a REG token
    (Chronos-2), decoupled forecast tokens that read the context (Timestral
    DHF). Difference: CPM spends context to train long horizons, DHF does
    not. No paper compares them on equal terms.

## Act 6. Covariates (5 slides)

33. **Covariates come in three kinds: past-only, known in the future, and
    static.** Weather observed so far, the calendar and holidays, the site
    of the counter. fev-bench has 30 tasks with known-future, 24 with
    past-only and 19 with static covariates. Differs from other fields:
    the future of some inputs is known at prediction time.
34. **Covariates enter as extra variates in the same token grid.** Each
    covariate is a row of patches with a role embedding. Known-future rows
    also fill the horizon positions. Alternatives: a linear regression on
    the side (TimesFM 2.5 XReg), covariates as table columns (TabPFN-TS,
    TabICL). No ablation compares these on one backbone.
35. **Attention masks set who reads whom.** Known-future covariates never
    read the targets, or target information leaks back through them (t0's
    two-hop argument). TiRex-2 and Timestral go further: no covariate reads
    the targets. In t0, targets and past covariates read each other. The
    mask matters: removing it costs TiRex-2 8.1 points, more than removing
    the covariates (6.6).
36. **Real data has few covariates, so models train on synthetic ones from
    a causal prior.** Base series from GP kernels, AR or ETS, coupled
    through a random lagged DAG with linear or nonlinear edges, then a role
    drawn for each node. t0 (causal graphs plus covariate effects: level
    shifts, spikes, decoys), TiRex-2 (7 couplers, each worth 2 to 3
    points), Chronos-2, CauKer. Link to TabPFN and TabICL, whose DAG is
    over the features of independent rows, not over series. Caveat: no
    paper trains with and without the prior and scores covariate tasks.
37. **On the bikes, covariates help where the series alone cannot know, and
    not always.** Notebook §8 and §9: holidays (t0 1.02 to 0.88), past
    weather (Timestral 0.866 to 0.812) with a shuffled-weather placebo. In
    the t0 report, known-future covariates hurt 11 of 30 tasks.

37a. **Many sites: a batch, a joint forecast, or cross-learning** (figure
    `multiseries.svg`). Every model forecasts a batch of independent series.
    Joint targets sit on the variate axis (t0, Toto, Timestral, TimesFM 3 up
    to 32). Chronos-2 `cross_learning` makes the whole batch one group.
37b. **Other series are not covariates.** Table: role (input against
    target), known future, one-way against two-way attention, a few against
    hundreds, leakage through batches that mix origins.
37c. **On the bikes, a long context beats learning across sites.** Notebook
    §7 joint forecast: 0.781 to 0.779 (t0). §10, 118 counters, Chronos-2
    cross-learning: 0.627 to 0.619 at 2048 steps, while context alone goes
    0.983 to 0.627. Chronos-2 report: modest gains.

## Act 7. The training recipe (3 slides)

38. **Data is a mix of real corpora and synthetic generators.** Real
    (Chronos corpus, GIFT-Eval pretraining) against synthetic (KernelSynth,
    TSMixup, SCM priors). Synthetic-only models come close: Chronos-2-Synth,
    TempoPFN, Timestral stage 1. Compute is small (t0-alpha: 28 h on 4 H100).
39. **Training comes in stages: short windows, then long contexts and more
    variates.** Common practice (Chronos-2, TiRex-2, Timestral, t0
    curriculum from 10% to 40% multivariate), but no stage or curriculum
    ablation is published. Context gains saturate near two seasonal
    periods. Notebook §11 for the bikes.
40. **Evaluation must keep the training corpus out of the test set.** Only
    6% of 401 datasets were never used to train any of 22 models. Three
    answers: self-reported overlap (fev-bench), a clean pretraining split
    (GIFT-Eval), fresh data (TIME). The top of fev-bench is a tie led by
    non-zero-shot systems. Promote benchmark_tsfm (after fixing its fev
    horizons).

## Act 8. Taking stock (3 slides)

41. **What became mainstream, and what forecasting changes.** Three columns:
    the principle, what differs from LLMs, and whether an ablation backs
    it. Size does not buy what it buys in LLMs.
42. **Open problems.** Covariate use is not selective, no SCM ablation on
    covariate tasks, no CPM against DHF comparison, joint forecasts,
    calibration that benchmarks do not aggregate, irregular sampling.
43. **Now, your turn.** Open the notebook. QR code, Colab badge. Handoff to
    the hands-on, then to Mantis and the EEG part.

## Figures to make

| Slide | Figure | Source |
|---|---|---|
| 3 | week of Sébastopol, original and shuffled | `data/sebastopol.parquet` |
| 5 | zoom from a day to five years | same |
| 6 | monthly mean and std | same |
| 7 | missing values of the 2025 counters | `data/bike-counters-2025.parquet` |
| 11, 12 | forecast with context and fan chart | notebook §2 |
| 16 | rolling origins on a timeline | notebook §4 |
| 22 | model timeline | model cards |
| 23 | pipeline of the common recipe | SVG or `<tm-flow>` |
| 25 | patch size against horizon | arXiv 2611.02750 |
| 27, 35 | time and variate attention axes, asymmetric mask | SVG (`img/tsfm_figs.py`) |
| 28 | direct against rollout fan charts | notebook §5 |
| 30, 31 | three masks, contiguous block of random length | `mae.svg` variants |
| 36 | DAG prior: graph and the series it generates | script in `img/` |
| 37 | Easter Monday with and without holidays | notebook §8 |
| 39 | MASE against context length | notebook §11 |

## Trimming notes

- **25 min version**: keep 1 to 3, 8, 9, 11 to 13, 16, 20 to 23, 27, 28, 31,
  34, 36, 38, 41, 43.
- **15 min version**: keep 1, 2, 3, 8, 11, 16, 20, 23, 27, 31, 34, 36, 41, 43.
  The notebook then carries the evidence.
- Act 1 and Act 2 can shrink to 4 slides if the other parts of the tutorial
  introduce time series themselves.
