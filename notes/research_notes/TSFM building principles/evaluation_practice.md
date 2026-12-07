# Forecasting practice and evaluation of TSFMs: what benchmarks show about the principles that matter

Scope: 2024-2026 evidence. Tags: [preprint] = arXiv only, no peer-reviewed venue found. [check] = from prior knowledge or a secondary source, not re-read for these notes. [own computation] = recomputed by us from the public fev-bench result CSVs (github.com/autogluon/fev, `benchmarks/fev_bench/results/`, repo state of 2 Dec 2026, last commit "Add PathFM models to fev-bench (#235)"), with the fev-bench protocol: skill = 1 - geometric mean of clip(error / Seasonal-Naive error, 0.01, 100), tasks where a model was trained on the data replaced by Chronos-Bolt scores, failed tasks replaced by Seasonal Naive. Our recomputation reproduces the paper's headline numbers (Chronos-2 SQL skill 47.3, TiRex 42.6, TimesFM-2.5 42.2, Stat. Ensemble 20.7), so the protocol matches. Script: `~/workspace/tmp/evalres/scripts/fev_skill.py` (scratch, to move or delete).

## 1. Benchmarks: what each covers, metrics and aggregation

### Takeaway
The field converged in 2025-2026 on three zero-shot benchmarks (GIFT-Eval, fev-bench, TIME). All three normalize errors by Seasonal Naive and aggregate with a geometric mean or ranks, and they report MASE for points and a quantile/CRPS-type score for distributions. Only fev-bench tests covariates and multivariate tasks as such. The older long-horizon benchmarks (TFB, BasicTS, ProbTS) evaluate trained models on a handful of legacy datasets, which are now largely inside pretraining corpora.

### Cited Findings
- **GIFT-Eval** (Aksu et al., Salesforce, arXiv 2410.10393, v2 Nov 2024) [preprint]: 23 datasets (15 univariate, 8 multivariate), 144,246 series, 7 domains, 10 frequencies, 97 dataset/frequency/horizon configurations. Medium and long horizons are 10x and 15x the short one. Ships a "non-leaking" pretraining split of about 230B points. Paper metrics: MAPE and CRPS normalized by Seasonal Naive, with average rank over the 97 configurations as headline; the public leaderboard reports MASE and CRPS. — [GIFT-Eval HTML](https://arxiv.org/html/2410.10393)
- The GIFT-Eval paper's own numbers do not match each other: abstract says 177M points, the Section 3.2 table totals 157,981,412, and the pretraining corpus is given as 230B or 240B in different places. — [GIFT-Eval HTML](https://arxiv.org/html/2410.10393)
- **fev-bench** (Shchur et al., Amazon, arXiv 2509.26468, v5 4 Nov 2026, NeurIPS 2026 Evaluations & Datasets track): 100 tasks from 96 datasets, 7 domains (energy 26, cloud 20, retail 20, econ 10, health 8, mobility 7, nature 5), frequencies from 1-minute to yearly. 46 tasks have covariates (30 known dynamic, 24 past dynamic, 19 static, non-exclusive) and 35 are multivariate. Rolling windows: up to 20 for small datasets, 1 for large ones. A 20-task fev-bench-mini exists. — [fev-bench HTML](https://arxiv.org/html/2509.26468)
- fev-bench metrics: MASE (point) and SQL, the scaled quantile loss over levels 0.1 to 0.9 (probabilistic). WQL and WAPE only in the supplement. Skill score S = 1 - exp(mean log clip(E_model / E_SeasonalNaive, 0.01, 100)); the authors note the geometric mean makes the ranking invariant to the baseline choice. Win rate = share of pairwise task comparisons won, ties as half. 95% CIs by paired bootstrap over tasks (B = 1000). — [fev-bench HTML](https://arxiv.org/html/2509.26468)
- **TIME** (Qiao et al., arXiv 2602.12147, ICML 2026, PMLR v306): 50 freshly collected datasets, 98 tasks, a task being a (dataset, horizon) pair with horizons chosen for operational relevance. Human-in-the-loop curation (Ljung-Box white-noise screen, IQR outlier filter). MASE and CRPS normalized by Seasonal Naive, geometric mean, non-overlapping rolling windows. Excludes exogenous covariates by design. Adds pattern-level leaderboards: each variate is tagged by 7 STL/stationarity features (trend strength, linearity, seasonality strength, ACF-1 of residual, spectral entropy, ADF stationarity...). — [TIME HTML](https://arxiv.org/html/2602.12147v3); [ICML page](https://icml.cc/virtual/2026/poster/66086)
- **ProbTS** (Zhang et al., arXiv 2310.07446, NeurIPS 2024 D&B): unified platform for point and distributional forecasting over short and long horizons; argues that the data characteristics behind each forecasting setting bias method design, and that this extends to foundation models. — [ProbTS abstract](https://arxiv.org/abs/2310.07446)
- **TFB** (Qiu et al., arXiv 2403.20150, PVLDB 2024) and **BasicTS** (Shao et al., arXiv 2310.06119, TKDE): benchmarks of trained (non-foundation) forecasters, mostly on the ETT/Weather/Electricity/Traffic long-horizon suite with MSE/MAE on normalized data. [check]
- **FoundTS** (arXiv 2410.11802) benchmarks TSFMs in zero-, few- and full-shot settings. [preprint] [check: only the title seen] — [FoundTS](https://ar5iv.labs.arxiv.org/html/2410.11802)
- **QuitoBench** (arXiv 2603.26017) is a 2026 forecasting benchmark that treats context length as an axis of evaluation. [preprint] [check: search snippet only] — [QuitoBench](https://arxiv.org/pdf/2603.26017)
- **BOOM** (Datadog, in arXiv 2505.14766) is an observability benchmark released with Toto. — [Toto paper](https://arxiv.org/html/2505.14766v1)
- Leaderboard snapshots: fev-bench results in the autogluon/fev repo hold 58 result files as of 2 Dec 2026, with entries typed `pretrained`, `closed-api`, `system` or `statistical` in `models.yaml`. The GIFT-Eval results folder holds 177 entries, last updated 2 Dec 2026 (submission "TS-Evolve-v1"). Both HF Spaces did not render through our fetch tool. — [fev repo](https://github.com/autogluon/fev/tree/main/benchmarks/fev_bench); [GIFT-Eval repo](https://github.com/SalesforceAIResearch/gift-eval)
- **benchopt/benchmark_tsfm** (state of 2 Dec 2026): one objective for forecasting, classification, anomaly and event detection. Forecasting datasets include `fev`, `gifteval`, `monash`, `enedis`; solvers include Chronos-2, Timestral, TabICL, TabPFN, Toto-2, a t0 API, naive and seasonal naive. Aggregation is Elo from a Bradley-Terry MLE with 200-round bootstrap CIs over datasets, following TabArena (arXiv 2506.16791), anchored at Seasonal Naive = 1000. — [benchmark_tsfm](https://github.com/benchopt/benchmark_tsfm), files `objective.py`, `benchmark_utils/elo.py`
- benchmark_tsfm's `fev` dataset uses a frequency-based horizon heuristic, not fev-bench's per-task spec ("FEV does not publish a per-dataset horizon spec, so we don't try to mirror one"). — [datasets/fev.py](https://github.com/benchopt/benchmark_tsfm/blob/main/datasets/fev.py)

### Inferences
- Seasonal-Naive normalization plus geometric-mean aggregation is now the shared currency across GIFT-Eval, fev-bench and TIME. benchmark_tsfm adds a third aggregation (Bradley-Terry Elo), which is natural for a multi-task benchmark but makes its numbers not directly comparable to leaderboard skill scores.
- fev-bench does publish per-task horizons in `benchmarks/fev_bench/tasks.yaml` (we read it). The comment in benchmark_tsfm's `fev.py` is therefore out of date: aligning on `tasks.yaml` would make benchmark_tsfm results comparable to fev-bench. This is a concrete improvement to propose.
- For a tutorial: only fev-bench can answer "do covariates help" at scale. TIME is the strongest answer to "is it leakage", but it excludes covariates.

### Gaps
- GIFT-Eval and fev-bench HF leaderboards could not be rendered, so no official snapshot table for GIFT-Eval; the GIFT-Eval leaderboard could be recomputed from `results/*/all_results.csv` the same way we did for fev-bench.
- TFB and BasicTS details are from memory and not re-checked.

## 2. What the results show about principles

### Takeaway
Five robust signals. (i) Covariate-aware models hold their accuracy on covariate tasks while univariate models lose 5 to 9 skill points there, and within-model ablations give +6 to +8 points from covariates. (ii) Longer context helps up to a saturation length tied to the seasonal period, not indefinitely. (iii) Direct multi-step decoding beats recursive rollout for accuracy, calibration and cost. (iv) Size gives small, saturating gains: 10x more parameters buys about 1 to 4 skill points. (v) TSFMs beat local statistical methods and tuned global trees by a wide margin on aggregate, but simple baselines still win on a sizeable share of individual series and on unusual frequencies.

### Cited Findings

**(i) Covariates**
- fev-bench ablation on the 42 tasks with dynamic covariates: Chronos-2 47.0% SQL skill with covariates vs 40.9% without (+6.1); TabPFN-TS 42.5% vs 34.1% (+8.4). — [fev-bench HTML](https://arxiv.org/html/2509.26468)
- t0 paper: known-future covariates raise t0-alpha's fev-bench skill by 6.3 points across 30 tasks. — [t0, arXiv 2609.24559](https://arxiv.org/abs/2609.24559) [preprint]
- Chronos-2 report: on the fev-bench covariate subset Chronos-2 "outperforms baselines by a large margin", TabPFN-TS second; energy (16 tasks) and retail (17 tasks) case studies show the same, numbers only in figures. — [Chronos-2, arXiv 2510.15821](https://arxiv.org/html/2510.15821) [preprint]
- [own computation] SQL skill on the 42 dynamic-covariate tasks vs the 58 others: covariate-blind models drop, covariate-aware models stay flat.

  | Model | covariates in model | skill on cov. tasks | skill on other tasks | gap |
  |---|---|---|---|---|
  | TimesFM-2.5 | no | 37.4 | 45.5 | -8.1 |
  | Toto-2.0 2.5B | no | 38.8 | 48.2 | -9.4 |
  | TiRex | no | 38.7 | 45.2 | -6.5 |
  | Chronos-Bolt | no | 35.9 | 41.0 | -5.1 |
  | Chronos-2 | yes | 47.0 | 47.5 | -0.5 |
  | TimesFM-3 | yes | 49.0 | 49.0 | 0.0 |
  | t0-gamma | yes | 49.3 | 49.5 | -0.2 |
  | Timestral-209M | yes | 50.7 | 50.1 | +0.6 |
  | TiRex-2 | yes | 44.8 | 46.0 | -1.2 |
  | TabPFN-TS-3 | yes (columns) | 43.3 | 43.0 | +0.3 |
  — [fev results](https://github.com/autogluon/fev/tree/main/benchmarks/fev_bench/results)
- SimpleTimeBench: Chronos-2, Moirai and Toto "consistently underuse leading indicators available in observed covariates" on real sensor data and fail simple trend and periodic patterns; fine-tuning Chronos-2 fixes some patterns and breaks others. — [Ghoroghchian et al., arXiv 2610.02058](https://arxiv.org/abs/2610.02058) [preprint]

**Multivariate modelling**
- fev-bench, 35 multivariate tasks: Chronos-2 55.0% multivariate vs 54.4% univariate mode; Toto-1.0 54.7% vs 54.1%. The authors call the gains modest. — [fev-bench HTML](https://arxiv.org/html/2509.26468)
- Chronos-2 report: on 26 multivariate tasks, in-context cross-learning gives "only modest gains" and univariate mode already beats Toto-1.0. — [Chronos-2](https://arxiv.org/html/2510.15821)
- GIFT-Eval (2024): PatchTST best on multivariate data, iTransformer second; Moirai was then the only multivariate foundation model. — [GIFT-Eval HTML](https://arxiv.org/html/2410.10393)

**(ii) Context length**
- Chronos-2: extending context from 2048 to 8192 "yields gains, particularly on GIFT-Eval" (figure only). — [Chronos-2](https://arxiv.org/html/2510.15821)
- t0-alpha: accuracy within 1% of full context from 4096 steps (from our model cards, read in the t0 paper). — `notes/model_cards.md`; [t0](https://arxiv.org/abs/2609.24559)
- "Context Saturation in Zero-Shot TSFMs" (Nogales, Butera, Ferrante, Alippi, ICML 2026 workshop): defines a context saturation length; for series with a dominant period P, saturation is reached at about W = 2P, and performance curves of different series align when plotted against W/P. Criticizes evaluating TSFMs only at the longest available context. — [ICML 2026 page](https://icml.cc/virtual/2026/68280); [OpenReview](https://openreview.net/forum?id=oHM0cg2YkF)
- ProbTS: longer windows did not give consistent gains, and longer context hurt Moirai on Electricity. — [ProbTS PDF](https://arxiv.org/pdf/2310.07446) [check: search snippet]
- arXiv 2605.08217 reports error rising with context on stochastic series (PatchTST, -68% accuracy from 720 to 3000) [preprint] [check: search snippet, workshop-scale]; QuitoBench reports 43-50% gains for foundation models from short to long context [check: search snippet]. — [2605.08217](https://arxiv.org/abs/2605.08217); [QuitoBench](https://arxiv.org/pdf/2603.26017)
- Released checkpoints silently truncate: Chronos-2 8192, TiRex and TiRex-2 2048 steps. — `notes/model_cards.md`

**(iii) Direct vs autoregressive decoding, long horizons**
- GIFT-Eval (2024): PatchTST beats foundation models on medium and long horizons; the authors attribute the decline of TimesFM and Chronos to error accumulation in recursive decoding by decoder-only models. — [GIFT-Eval HTML](https://arxiv.org/html/2410.10393)
- Calibration study (Adler, Chang, Draxler, Abdi, Smyth, arXiv 2510.16060): AR-based TSFMs are consistently overconfident at long horizons (Moirai 2.0 branching: centered calibration error often > 0.15 at horizons 16 and 32); non-AR TiRex and YingLong are better calibrated and cheaper. — [arXiv 2510.16060](https://arxiv.org/html/2510.16060v1) [preprint]
- Chronos-Bolt (direct 64-step quantile decoding) vs Chronos (AR token sampling): 5% lower error, up to 250x faster, 20x less memory, author-reported. — `notes/model_cards.md`
- All 2025-2026 covariate-aware models decode the horizon in one pass with masked/placeholder tokens (Chronos-2, TimesFM-3, TiRex-2, Timestral, t0) and only roll out beyond 1024 steps (320 for TiRex-2). — `notes/model_cards.md`
- Classical result: direct and multi-output (MIMO) strategies generally beat recursive ones on multi-step forecasting (Ben Taieb, Bontempi et al., "A review and comparison of strategies for multi-step ahead time series forecasting based on the NN5 competition", Expert Systems with Applications 2012). [check]

**(iv) Model size**
- Chronos-2 small (28M) lags base (120M) by "as little as 1% point" of skill on GIFT-Eval, at about 2x faster inference. — [Chronos-2](https://arxiv.org/html/2510.15821)
- GIFT-Eval (2024): scaling laws hold only in the energy domain or for univariate forecasting, and only on rank metrics. — [GIFT-Eval HTML](https://arxiv.org/html/2410.10393)
- Toto 2.0 (arXiv 2605.20119, 4M to 2.5B) claims forecast quality improves reliably with size, without quantifying it in the abstract. — [Toto 2.0](https://arxiv.org/abs/2605.20119) [preprint]
- [own computation] fev-bench SQL skill within model families: Toto-2.0 4M 40.7, 22M 42.9, 313M 44.2, 1B 44.4, 2.5B 44.4. Timestral 5M 46.2, 28M 48.4, 123M 50.2, 209M 50.4. "Simons" 25M 47.7, 60M 47.6, 178M 48.6, 297M 48.4. PDM femto 47.9, pico 49.1, nano 50.3. — [fev results](https://github.com/autogluon/fev/tree/main/benchmarks/fev_bench/results)
- [own computation] Across families, a 5M Timestral (46.2) is within 1 point of Chronos-2 (120M, 47.3) and above Toto-2.0 2.5B (44.4). TiRex (35M) beats Toto-1.0 (151M) on fev-bench (42.6 vs 40.8 in the paper table). — [fev-bench HTML](https://arxiv.org/html/2509.26468)

**(v) TSFMs vs statistical, tuned global and tabular baselines**
- fev-bench SQL skill / win rate: Chronos-2 47.3 / 91.4%, TiRex 42.6 / 83.3%, TimesFM-2.5 42.2 / 79.6%, TabPFN-TS 41.5 / 69.7%, Chronos-Bolt 38.9 / 67.0%, TFT 32.2 / 51.4%, Stat. Ensemble 20.7 / 45.5%, CatBoost 23.0 / 34.4%, Seasonal Naive 0 / 19.6%. Median runtime per 100 series: Chronos-2 0.8 s, Chronos-Bolt 0.3 s, TabPFN-TS 109.4 s, Stat. Ensemble 146.9 s, TFT 828.8 s. — [fev-bench HTML](https://arxiv.org/html/2509.26468)
- [own computation] Other baselines on fev-bench (SQL skill): AutoARIMA 21.3, LightGBM 21.0, DeepAR 29.1, PatchTST 30.1, AutoTheta 5.5, AutoETS -26.8 (SQL; MASE skill +2.3, so its intervals are the problem). AutoARIMA, AutoETS, Stat. Ensemble and DeepAR have 96-97 of 100 tasks, the missing ones scored as Seasonal Naive.
- [own computation] Tabular FMs: TabPFN-TS 41.5, TabPFN-TS-3 43.1 SQL skill; TabPFN-TS gains most from covariates (+8.4, paper ablation). TabICL's forecaster is not on any public leaderboard and its docs say it "has not yet been evaluated on a large public benchmark". — `notes/model_cards.md`
- GIFT-Eval (2024 snapshot): Auto_Theta best on second-level data; deep models (iTransformer, PatchTST, TFT) best on minutely and hourly; foundation models best from daily to yearly; foundation models lose to PatchTST/TFT in Web/CloudOps and Transport. — [GIFT-Eval HTML](https://arxiv.org/html/2410.10393)
- TIME: TSFM advantages over Seasonal Naive are largest on trending, non-stationary and weakly-stable-seasonality series; on weakly seasonal series most TSFMs cluster at MASE about 0.7; Toto is 3rd on non-stationary but 6th on stationary series. Models produce conservative near-flat forecasts on highly variable series. — [TIME HTML](https://arxiv.org/html/2602.12147v3)
- A zero/few/full-shot benchmark found TiDE and Seasonal Naive best on 50% of its datasets. — [Benchmarking FMs for forecasting, CMSF 2025](https://doi.org/10.3390/cmsf2025011032) [check: search snippet]
- TSFMs degrade relative to statistical methods with longer periods, more noise, lower sampling rates and complex shapes on noisy periodic series. — [arXiv 2501.00889](https://arxiv.org/html/2501.00889v2) [preprint] [check: snippet]
- M-competitions: M4 found combinations of statistical methods hard to beat and the winner a hybrid; M5 was won by LightGBM global models. (Makridakis et al., IJF 2018/2020 and 2022.) The "Stat. Ensemble" in fev-bench is the SCUM-style median combination of ETS, ARIMA, Theta and CES (Petropoulos & Svetunkov, IJF 2020). [check]

### Inferences
- Covariates are the clearest principle supported by both ablations and cross-model comparisons: +6 to +8 skill from within-model ablations, and our between-task table shows the gap (5 to 9 points) closing to zero exactly for models that ingest covariates. Caveat: covariate tasks may also differ in difficulty, so the table alone is not causal; the ablations are.
- Cross-variate modelling of targets is much weaker evidence than covariates (+0.6 on fev-bench). The "alternate time and variate attention" design pays off mainly through covariates, not through joint targets. This tempers the brief's hypothesis.
- Context: the principled message is "enough seasonal cycles" (about 2 periods), not "as long as possible". For hourly bike counts with a weekly period (168), saturation would be reached near 336 steps if the W = 2P rule applies; the notebook can test this cheaply.
- Size: forecasting does not show LLM-style scaling on current benchmarks. Within families, the 10x step from about 20-30M to 200-300M gives 1 to 4 points; above 300M Toto-2.0 is flat. Data, covariates and decoding matter more than parameters.
- Direct decoding is supported by three independent lines: GIFT-Eval's recursive-decline observation, the calibration study, and classical multi-step results. All recent models adopt it, which matches the brief's hypothesis.
- "TSFM beats statistics" holds on aggregate by a factor of about 2 in skill over the statistical ensemble, at 100x lower runtime than AutoARIMA-style fitting. It does not hold per series: high-frequency, short-history and irregular series still favour simple or task-specific models.

### Gaps
- No exact numbers for the Chronos-2 context ablation (figure only).
- No independent controlled study of TabICL forecasting on fev-bench or GIFT-Eval; the tutorial's own runs would be the first.
- The t0 paper's long-horizon rollout and calibration results were not readable from the abstract.
- No benchmark ablation found that isolates direct vs AR decoding with everything else fixed in a modern TSFM.

## 3. Leakage, decontamination and the reliability of TSFM comparisons

### Takeaway
Leakage is pervasive and partly unmeasurable: only 6% of 401 datasets were never used in any of 22 TSFMs' training. Benchmarks respond in three ways: self-reported overlap with score imputation (fev-bench), decontaminated pretraining splits (GIFT-Eval) and fresh data (TIME). Decontaminated checkpoints (TiRex-2, t0-beta, TimesFM-3's corpus) are now a norm. Rankings at the top are within confidence intervals, depend on aggregation, and are increasingly occupied by closed APIs and "systems" that are neither reproducible nor zero-shot.

### Cited Findings
- Meyer, Kaltenpoth, Zalipski, Müller (Paderborn), "Rethinking Evaluation in the Era of TSFMs: (Un)known Information Leakage Challenges", arXiv 2510.13654 v3 (Feb 2026) [preprint]: across 22 TSFMs and 401 datasets, only 6% of datasets never appear in any model's pretraining or fine-tuning data. Two routes: direct train-test overlap (documented cases with > 50% better test scores; datasets often renamed, rescaled or resampled) and indirect leakage through temporally overlapping correlated series. Examples: GIFT-Eval's Alabama solar subset appears in Chronos, Lag-Llama and TTM pretraining data. Recommends test sets provably novel and a global temporal barrier after the latest training cutoff of every compared model, and treating resampled frequencies of the same process as dependent. — [arXiv 2510.13654](https://arxiv.org/html/2510.13654v3)
- Same paper, indirect-leakage experiment: a small transformer with 7 leaked stock indices (about 1,600 of 205,000 observations) beats the clean model in 8 of 10 seeds, up to 37% per run. The claim that larger models benefit more is argued, not measured. — [arXiv 2510.13654](https://arxiv.org/html/2510.13654v3)
- Selection bias (Roque et al., 2025, cited by Meyer et al.): with four cherry-picked test sets, 46% of models could appear state of the art. — [arXiv 2510.13654](https://arxiv.org/html/2510.13654v3) [check: secondary citation]
- GIFT-Eval authors: TimesFM, Chronos and Moirai pretraining data "exhibit partial data leakage issues for GIFT-Eval"; they retrained Moirai on the non-leaking split. — [GIFT-Eval HTML](https://arxiv.org/html/2410.10393)
- fev-bench leakage handling: contributors self-report overlap; flagged task scores are replaced by Chronos-Bolt (Base); 10 tasks flagged for at least one model; dropping them did not change the ranking. Paper leakage rates: TimesFM-2.5 10%, Toto-1.0 8%, TiRex 1%, Moirai-2.0 28%, Chronos-2 0%. — [fev-bench HTML](https://arxiv.org/html/2509.26468); [Chronos-2](https://arxiv.org/html/2510.15821)
- [own computation] All 2026 entries on fev-bench (TimesFM-3, TiRex-2, t0-gamma, Timestral, Toto-2.0, TabPFN-TS-3) self-report 0% leakage, meaning they were trained on fev-excluded corpora. — [fev results](https://github.com/autogluon/fev/tree/main/benchmarks/fev_bench/results)
- Decontaminated training: TiRex-2 ships separate decontaminated checkpoints for fev-bench and GIFT-Eval; t0-beta corpora exclude every fev-bench dataset; TimesFM-3 trains on GIFT-Eval Pretrain minus fev-bench-overlapping datasets; Chronos-2 excludes GIFT-Eval test splits. — `notes/model_cards.md`
- TIME's design rationale: legacy datasets are "likely to have been partially ingested into large-scale pre-training corpora", so it uses fresh data; it also notes leakage can occur between datasets from disjoint periods through temporal dependence. — [TIME HTML](https://arxiv.org/html/2602.12147v3)
- Statistical ties at the top: on fev-bench TiRex and TimesFM-2.5 have overlapping CIs; only Chronos-2's lead was significant at publication. — [fev-bench HTML](https://arxiv.org/html/2509.26468)
- Aggregation sensitivity: in TIME, variate-level rankings differ from task-level rankings, "rankings are significantly influenced by the level of aggregation". — [TIME HTML](https://arxiv.org/html/2602.12147v3)
- [own computation] The top of fev-bench (2 Dec 2026) is a cluster of 13 entries between 49.4 and 51.8 SQL skill. The top 5 are closed APIs or "systems": TimeRSI-1.5 (closed-api, zero_shot false), D-wabi (system, zero_shot false), CI-proto, ChakraTS API, TimeRSI-1.0. The best open-weight zero-shot entries are TimeH2O-v1 (50.8, non-commercial), Timestral-209M (50.4), t0-gamma (49.4), TimesFM-3 (49.0). — [fev models.yaml](https://github.com/autogluon/fev/blob/main/benchmarks/fev_bench/models.yaml)
- Agentic entries: TimeRSI (arXiv 2610.19725) is a "self-improved agentic deployment" for TSFMs evaluated on all 98 TIME tasks against 32 submissions. — [TimeRSI](https://arxiv.org/pdf/2610.19725) [preprint] [check: title/snippet]
- Author-reported vs independent: TimesFM-3, Timestral, TiRex-2 and TimeH2O each claim first place on GIFT-Eval or fev-bench depending on date and metric; the t0 report (third party for TiRex-2) ranks TiRex-2 fourth on fev-bench; the t0-gamma card and the Timestral card give slightly different t0-gamma GIFT-Eval numbers (CRPS 0.4503 vs 0.452). — `notes/model_cards.md`
- Kong et al., "Tracing the Evidence Behind Zero-Shot Time-Series Forecasting" (arXiv 2609.21425, ACM AI Summit 2026 visionary paper): proposes treating "zero-shot" as an evidence-access claim (frozen LLM prior, time-series pretraining, retrieval memory), audited by task interface, scoring, prediction-time context and resource budget. — [arXiv 2609.21425](https://arxiv.org/abs/2609.21425)
- benchmark_tsfm adds a behavioural test-time leakage probe: it perturbs the future target segment and checks that forecasts do not change (no false positives; future covariates are left untouched). This catches adapter bugs, not pretraining overlap. — [benchmark_utils/leakage.py](https://github.com/benchopt/benchmark_tsfm/blob/main/benchmark_utils/leakage.py)

### Inferences
- Two kinds of leakage need different tools: pretraining overlap (corpus lineage, decontaminated checkpoints, fresh data) and pipeline leakage (benchmark_tsfm's perturbation probe). The tutorial can show both.
- "Zero-shot" is now ambiguous on leaderboards: systems that tune, ensemble or search per task sit next to frozen checkpoints. Comparisons of building principles should restrict to open-weight pretrained entries with 0% leakage.
- Differences of 1-2 skill points at the top are below what aggregation choices and CIs can resolve. The principle-level signals in section 2 (covariates +6 to +9, statistical ensemble about 25 points below) are an order of magnitude larger, so they survive.
- The Paris bike counters (recent data from opendata.paris.fr, specific to the tutorial) are a natural fresh test set in the TIME sense, as long as the evaluation window is after every model's training cutoff.

### Gaps
- No measured study that leakage benefits scale with model size.
- GIFT-Eval Appendix F.2 (quantified leakage impact) not read.
- No independent reproduction of TimesFM-3 or Timestral numbers outside the vendors' fev submissions found.

## 4. What practitioners need that differs from other FM fields

### Takeaway
Forecast users need calibrated quantiles, known-future covariates, robustness to non-stationarity and regime changes, and low cost per series. Benchmarks now measure the first two directly (SQL, covariate tasks) and the third via fresh data and pattern slices; calibration and cost are reported but rarely aggregated.

### Cited Findings
- Calibration: zero-shot TSFMs (Chronos-Bolt, TimesFM, Moirai 2.0, TiRex, YingLong) have much lower probabilistic calibration error than N-BEATS and ARIMA on 5 of 6 datasets (e.g. M5 0.031-0.052 vs 0.108 and 0.131); all methods are poorly calibrated on Patents. Quantile, Student-t and mixture heads are similar; Gaussian heads are under-confident. WQL and MSIS correlate with MASE (rho about 0.90), so they do not measure calibration on their own. — [arXiv 2510.16060](https://arxiv.org/html/2510.16060v1)
- Known-future covariates: fev-bench has 30 tasks with known dynamic covariates (e.g. air temperature for load in ProEnFo GFC tasks, from `tasks.yaml`); TIME excludes covariates; GIFT-Eval has none. — [fev-bench HTML](https://arxiv.org/html/2509.26468); [fev tasks.yaml](https://github.com/autogluon/fev/blob/main/benchmarks/fev_bench/tasks.yaml)
- Non-stationarity: TSFM gains over Seasonal Naive are largest on non-stationary and trending series; near-flat forecasts on highly variable series. — [TIME HTML](https://arxiv.org/html/2602.12147v3)
- Simple patterns still fail: monotonic trends, periodic signals, leading indicators. — [arXiv 2610.02058](https://arxiv.org/abs/2610.02058)
- Cost: Chronos-2 0.8 s per 100 series vs 146.9 s for the statistical ensemble and 828.8 s for TFT (fev-bench medians); 300 series/s on an A10G for Chronos-2. Timestral vendor latency 17 ms (5M) and 113 ms (209M) per forecast on 8 CPU threads. TiRex-2 claims constant per-patch streaming cost, unlike transformers whose cost grows with context. — [fev-bench HTML](https://arxiv.org/html/2509.26468); [Chronos-2](https://arxiv.org/html/2510.15821); `notes/model_cards.md`; [TiRex-2 abstract](https://arxiv.org/abs/2607.01204)
- Licensing matters for deployment: TimesFM-3 weights are non-commercial; fev `models.yaml` records `commercial_use` per entry. — `notes/model_cards.md`; [fev models.yaml](https://github.com/autogluon/fev/blob/main/benchmarks/fev_bench/models.yaml)
- Practical post-processing used by vendors: symmetric averaging with the negated series, clipping at zero for non-negative histories, integer snapping (Timestral, t0). — `notes/model_cards.md`

### Inferences
- Contrast with LLM/vision FMs: here the pretraining task is the evaluation task, the output is a distribution scored by proper scoring rules, part of the input is known in the future, and the test distribution moves with time, so a static benchmark ages. That last point is why TIME-style fresh data and temporal barriers matter more than in NLP.
- For the bike notebook: report SQL/WQL and a coverage check (e.g. fraction inside the 10-90% band), compare with and without weather/calendar covariates, and report runtime, to mirror the four needs above.

### Gaps
- No benchmark aggregates calibration (coverage/PIT) across models; fev-bench and GIFT-Eval report only quantile losses.
- No systematic study of TSFM robustness to regime breaks (e.g. COVID) beyond the indirect-leakage example.

## 5. Placing the findings relative to benchmark_tsfm, the patch-size study and the bike notebook

### Takeaway
benchmark_tsfm is the only open benchmark that combines forecasting with other tasks, Elo aggregation and a behavioural leakage probe. Its forecasting arm currently diverges from fev-bench's task spec, which limits comparability.

### Cited Findings
- benchmark_tsfm: Elo/Bradley-Terry with bootstrap CIs (TabArena methodology), Seasonal Naive anchor, perturbation leakage probe, covariates contract (static, historical, future), datasets `fev`, `gifteval`, `monash`, `enedis`. — [benchmark_tsfm](https://github.com/benchopt/benchmark_tsfm)
- Our patch-size study (arXiv 2611.02750): the best patch size depends on the backbone and the horizon (from the brief). — `notes/review_brief.md`
- fev-bench uses fixed per-task horizons and window counts in `tasks.yaml`; benchmark_tsfm uses a frequency heuristic for horizons. — [fev tasks.yaml](https://github.com/autogluon/fev/blob/main/benchmarks/fev_bench/tasks.yaml); [datasets/fev.py](https://github.com/benchopt/benchmark_tsfm/blob/main/datasets/fev.py)

### Inferences
- A useful contribution of benchmark_tsfm to the evaluation debate: (a) add a fev-bench-spec mode reading `tasks.yaml`, so its numbers can be checked against the leaderboard; (b) report the covariate on/off ablation per model, the strongest principle signal; (c) report a context-length sweep normalized by seasonal period; (d) a fresh dataset (Enedis, Paris bikes) as a leakage-free slice.
- The patch-size study fits the "decoding and horizon interact with architecture" story of section 2(iii): no single tokenization is best across horizons, which is consistent with long-horizon results changing ranks in GIFT-Eval.

### Gaps
- We did not run benchmark_tsfm here; whether its current forecasting results agree with fev-bench rankings is untested in these notes.
