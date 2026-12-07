# Masking objectives, covariates in the architecture, and SCM priors in TSFMs (2024-2026)

Scope: (A) masked-horizon objectives, with contiguous patch masking (CPM) first; (B) how covariates enter the architecture; (C) synthetic priors that build covariates from a random DAG/SCM.
Tags: [preprint] means not peer reviewed. [check] means a detail I did not confirm in a primary source during this session. It comes from background knowledge or a secondary source.
Model cards (`notes/model_cards.md`) are treated as verified and not repeated. This file adds mechanisms, quotes and ablations.
The t0 report was read in full text (PDF extracted locally). The other papers were read through the arXiv HTML. TimesFM 3 code was read from the GitHub repo (`src/timesfm3/torch/model.py`, `transformer.py`, `cpm_revin_refine.py`).

## (A) Masking objectives for forecasting: CPM and its relatives

### Takeaway
CPM comes from TiRex (arXiv 2505.23719, NeurIPS 2025), not from TimesFM. TiRex blanks random runs of whole patches during training and treats the future at inference as missing patches. Toto-2, TimesFM 3, t0 and TiRex-2 reuse it. In TiRex's own ablation it is the only variant that improves long horizons without hurting short ones. Chronos-2 (future patches after a REG token, sampled number of output patches) and Timestral (DHF: separate forecast tokens) reach the same inference behavior, a one-pass direct multi-patch forecast, by other routes. No public ablation compares CPM, DHF and Chronos-2-style future tokens head to head.

### Cited Findings

**CPM as introduced by TiRex (2505.23719) [NeurIPS 2025]**
- Definition: "CPM randomly masks full and consecutive patches in pre-training" (Sec. 2.1). At inference, "TiRex treats future inputs as missing values". A masked patch "is represented as 'missing values' in the model input". — [TiRex, arXiv 2505.23719](https://arxiv.org/html/2505.23719)
- Sampling: the number of consecutive masked patches is drawn uniformly from 1 to a maximum, and a masking probability is drawn uniformly from 0 to a maximum. A block-level Bernoulli mask is then repeated over the series. Adjacent blocks can merge, so "the actual maximum of consecutive masked patches can be greater than" the nominal one. The maximum values and their sensitivity analysis are in App. D.4 (not read). — [TiRex](https://arxiv.org/html/2505.23719)
- Motivation: autoregressive rollout "reinitializes the probabilistic forecast at each step". The xLSTM state carries uncertainty over masked patches instead. — [TiRex](https://arxiv.org/html/2505.23719)
- **Ablation (Table 1, CRPS / MASE, lower is better)**. TiRex with CPM: GIFT-Eval overall 0.411 / 0.647, long-term 0.325 / 0.450, short-term 0.455 / 0.696, Chronos-ZS WQL 0.592. "Naive multi-patch" (multi-patch prediction only at the end of the sequence): 0.424 / 0.662, long 0.335 / 0.460, short 0.475 / 0.718, Chronos-ZS 0.650. Next-token training with AR inference: 0.445 / 0.704, long 0.370 / 0.518, short 0.471 / 0.719, Chronos-ZS 0.589. Authors: "only CPM enables strong long-term performance without degrading short-term performance". Naive multi-patch "diminishes the short-term forecasting performance". — [TiRex](https://arxiv.org/html/2505.23719)

**TimesFM 3 (Google, Aug 2026, no paper)**
- Blog: "The model appends masked placeholder tokens for the future horizon alongside the observed context". "Target and past-covariate series are masked in the horizon", while "past–future covariates remain visible". "The model fills in all masked horizon patches simultaneously, with no iterative loop required." The blog does not describe how masked block lengths are sampled in training and reports no ablation. — [Google Research blog](https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/)
- Precursor: "Up until TimesFM-2.5 (released in September 2025), our models were strictly limited to univariate forecasting". TimesFM 2.5 decodes autoregressively over 128-step output patches (model card), so it has no CPM. I found no evidence of a CPM precursor in 2.5. — [blog](https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/); `notes/model_cards.md`
- Code (inference path only). `_preprocess` takes `patch_cpm_mask: (b, n) bool ... target variates at True positions are additionally masked (used for horizon CPM masking)`. The mask is applied only to targets: `cpm_target_only = cpm_bvnp & patch_is_target`. Past-and-future covariate tokens concatenate the current patch with a "rolled" future output patch (`get_output_patch_via_roll`). That future part is zeroed for targets (`masks_fcov = ... | patch_is_target`). — [timesfm3/torch/model.py](https://github.com/google-research/timesfm/blob/master/src/timesfm3/torch/model.py)
- What masked tokens attend to (code). Time attention is causal (`make_attn_mask(..., causal=True)`), and fully masked patches are dropped as keys: `attn_mask = attn_mask & (~patch_mask[:, None, None, :])`. A patch counts as masked "if ALL points are masked". So a masked horizon token queries the observed past of its own row, earlier patches that are not fully masked, and, through variate attention, the other variates at the same patch index. No other masked target patch serves as a key. — [transformer.py](https://github.com/google-research/timesfm/blob/master/src/timesfm3/torch/transformer.py), [model.py](https://github.com/google-research/timesfm/blob/master/src/timesfm3/torch/model.py)
- Normalization across the masked horizon. `cpm_iterative_revin_refine` "Refines RevIN stats at CPM-masked patches via iterative estimation": the stats frozen at the last observed patch "are replaced with stats that also incorporate model-estimated values for all CPM patches that precede p" (median quantile used as the point estimate). — [cpm_revin_refine.py](https://github.com/google-research/timesfm/blob/master/src/timesfm3/torch/cpm_revin_refine.py)
- Training-time CPM sampling for TimesFM 3: not in the released code (which has inference only) and not in the blog. See Gaps.

**t0 (The Forecasting Company, arXiv 2609.24559) [preprint]**
- "Spans of one to sixteen patches are blanked at random on each target row independently. The training objective, however, remains the next-patch prediction loss. It is computed at every patch boundary, whether or not the patches read by the model were blanked." So t0 combines CPM with a teacher-forced next-patch loss. Time attention is causal. — [t0 report, Sec. 4.2](https://arxiv.org/abs/2609.24559)
- Inference: for H ≤ 1024 "the horizon is appended to the context as blanked patches and a single forward pass yields the quantiles". This "already extrapolates the training regime, where at most 512 target steps were blanked". Beyond 1024 it rolls out with one path per quantile level (the Chronos-2 strategy), while Toto-2 feeds the median back. — [t0, Sec. 4.3](https://arxiv.org/abs/2609.24559)
- **Rollout ablation (Sec. 5.5, 138 sub-hourly GIFT-Eval series, context 8192, horizon 3072)**. One pass with the CPM mask extended to 3072 steps (3x the released limit) "decodes three times the released horizon without breaking down": 1.32x baseline CRPS, against 1.31x for quantile-path rollout. Median-path rollout is dominated: "less accurate than the one pass at 2.4 times its inference time". Quantile paths "cost 14 times the one pass and buy a 3% gain on the third iteration only". Main lesson: "The lever on long horizons is therefore context, not the reducer". Re-anchoring on true data every 1024 steps removes ~30%, and one-patch-ahead from true context scores 0.54x baseline. — [t0, Sec. 5.5](https://arxiv.org/abs/2609.24559)
- Lineage in t0's related work: "The two types of models blur under the contiguous patch masking (CPM) introduced by TiRex ... Toto-2 and TimesFM-3.0 both reuse it". Encoder-only models like Chronos-2 "split each training example into a context and a future window. They then compute the quantile loss on the future window alone". Decoder-only models like Toto-2 "rely on teacher forcing and next-patch prediction with causal attention". — [t0, Sec. 2](https://arxiv.org/abs/2609.24559)

**TiRex-2 (arXiv 2607.01204) [NeurIPS 2026 oral per README]**
- Future appended as masked (NaN) patches (model card). The loss is pinball, "applied at every output time step (not only on the horizon)". "Missing values are excluded from both sum and normalisation." The HTML excerpt I read mentions contiguous NaN patch blocks only as augmentation (Sec. 3.4). — [TiRex-2](https://arxiv.org/html/2607.01204) [check: exact CPM schedule in TiRex-2, in the unread second half of the paper]

**Chronos-2 (arXiv 2510.15821) [preprint]**
- A REG token "serves both as a separator token and an attention sink" between context and future patch embeddings. Future tokens carry known-covariate values, and "the entries corresponding to targets and past-only covariates are set to missing values". "The number of output patches is randomly sampled for each batch during training." The loss is "computed only on target dimensions". The model is encoder-only (bidirectional), with a direct multi-step quantile head. — [Chronos-2](https://arxiv.org/html/2510.15821)

**Timestral DHF (Mistral, tech report arXiv 2610.37585) [preprint]**
- "dhf uses separate tokens for observed context patches and for forecast positions". Context tokens never attend to prediction tokens. Prediction tokens attend to the context before their forecast block and to earlier and current prediction tokens of the same block (Fig. 5). Block lengths come from a distribution that "determines how often each forecast distance is trained". Context representations are "computed once and shared by all blocks". The cost is about twice the training tokens. — [Timestral report, Sec. 3.1](https://arxiv.org/html/2610.37585)
- The argument against CPM: "Unlike cpm, dhf does not mask context patches to create longer forecast distances". In CPM "training longer forecast distances removes context". The blog adds that under DHF "every observed value thus serves as both target and context", and that horizon length and missing-data augmentation "can be tuned independently". **No numeric ablation of DHF against CPM** in the report or the blog. — [Timestral report](https://arxiv.org/html/2610.37585); [Mistral blog](https://mistral.ai/news/timestral/)

**Earlier objectives (background, details [check])**
- Moment (arXiv 2402.03885, ICML 2024): MAE-style random patch masking with reconstruction, aimed at multi-task use. Forecasting needs a fine-tuned head. — [Moment](https://arxiv.org/abs/2402.03885) [check: masking ratio ~30%]
- Timer (arXiv 2402.02368, ICML 2024) and TimesFM 1 (arXiv 2310.10688, ICML 2024): decoder-only next-patch prediction. TimesFM 1 uses an output patch (128) longer than the input patch (32) to cut AR steps, and random masking of the start of context to cover all context lengths. — [TimesFM](https://arxiv.org/abs/2310.10688), [Timer](https://arxiv.org/abs/2402.02368) [check: details from background knowledge]
- Moirai (arXiv 2402.02592, ICML 2024): masked encoder in which the forecast horizon is a masked suffix, with a learned mask embedding. Context and horizon lengths are sampled in training (any-horizon). — [Moirai](https://arxiv.org/abs/2402.02592) [check: exact sampling ranges]

### Inferences
- A taxonomy that fits the 2026 models: (i) teacher-forced next-patch with AR rollout (Timer, TimesFM 1/2.5, Toto-1). (ii) Masked horizon suffix in an encoder (Moirai, Chronos-2). (iii) CPM, random contiguous blank spans anywhere plus a horizon blank at inference (TiRex, TiRex-2, Toto-2, TimesFM 3, t0). (iv) Separate forecast tokens (Timestral DHF). (ii) to (iv) all give one-pass direct forecasts over the horizon. They differ in whether the training horizon "eats" the context (CPM) or not (DHF, Chronos-2).
- The only clean ablation of the principle "direct masked multi-patch beats AR" is TiRex Table 1 (one lab, one backbone, a recurrent one). t0 Sec. 5.5 adds that one-pass CPM extrapolates 3x beyond its trained span on a transformer. That makes it a reasonable tutorial principle, but supported by two sources, not field-wide.
- In TimesFM 3, masked target patches are excluded as attention keys. Masked tokens therefore only "pull" from the observed past and from covariates, which keeps them from conditioning on each other's empty embeddings. Inferred from code, not documented.
- Link to the patch-size study (2611.02750): CPM blanks whole patches, so the patch length sets the granularity of training horizons and of missing-data spans. A backbone- and horizon-dependent best patch size fits this coupling. This is our inference and untested.

### Gaps
- How TimesFM 3 samples masked block lengths in training (min/max span, probability, whether always a suffix) is not documented. The blog, HF card and inference code are silent. Only TiRex (App. D.4, not read) and t0 (1 to 16 patches) give numbers.
- No head-to-head ablation of random (MAE) vs contiguous masking for forecasting was found. TiRex compares CPM only to naive multi-patch and next-token.
- No numeric ablation of DHF vs CPM. Timestral argues it qualitatively only.
- Toto-2 (Khwaja et al., "Toto 2.0: Time series forecasting enters the scaling era", cited by t0 as reusing CPM) was not read. Its arXiv id was not visible in the t0 reference excerpt.

## (B) How covariates enter the architecture

### Takeaway
The 2026 consensus is to give each covariate its own row of patch tokens, to alternate time attention with permutation-equivariant variate attention at each patch index, to carry known-future covariates into the horizon positions, and to mask the information flow asymmetrically so that targets read covariates but never the reverse. TiRex-2 has the only component ablation. Removing group attention costs 18.7 skill points on the known-future covariate subset of fev-bench, removing the asymmetric mask 8.1, dropping known-future covariates 6.6, and dropping the reverse pass 4.6. Chronos-2 and t0 show with paired "covariates on/off" runs that the gain concentrates on covariate tasks and is not universal.

### Cited Findings

**Variates as rows, variate/group attention**
- Chronos-2: "This layer aggregates information across time series that belong to the same group at a given patch index", masked to stay within groups, with no positional embedding because group members lack order. Categorical covariates are target-encoded for univariate targets and ordinal-encoded for multivariate targets. — [Chronos-2, Sec. 3.1-3.2](https://arxiv.org/html/2510.15821)
- TimesFM 3 blog: "Tokens attend vertically across series". A past-future covariate token "concatenates the current patch with future patches, allowing the model to peek at upcoming known signals" (code: `get_output_patch_via_roll`, rolls = 64/32 = 2 input patches ahead). Max 32 variates per pass (model card). — [blog](https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/); [model.py](https://github.com/google-research/timesfm/blob/master/src/timesfm3/torch/model.py)
- t0: role embedding "added to a learned embedding of the role of the variate (either target y, past covariate x, or known-future covariate z)". Variate attention has "no positional encoding to remain permutation equivariant". Pattern: 2 time-attention layers, then 1 variate-attention layer. — [t0, Sec. 4.1](https://arxiv.org/abs/2609.24559)

**Asymmetric masks and the leakage argument**
- t0: "The time attention is causal for target y and past covariates x, while known-future z attend bidirectionally over 1:T+H". "While target y and x attend to one another, known-future z are read by the two other roles without attending back. This avoids a two-hop future information leakage that the alternating attention would otherwise open." The mechanism: had z "absorbed target content at some step s, a later time layer would carry that content to every earlier step t < s, and a later variate layer would hand it to the target at t". — [t0, Sec. 4.1](https://arxiv.org/abs/2609.24559)
- TiRex-2: "target queries may read covariate keys, but covariate queries cannot read target keys". "Future-known covariate tokens are additionally processed in reverse by the same weight-tied xLSTM", fused linearly. A leakage proposition (Prop. 1) is attached. — [TiRex-2, Sec. 3.2](https://arxiv.org/html/2607.01204)
- Timestral: roles "enter the model only through the attention masks and the choice of normalisation". Known-future context tokens "attend over the entire window, including the forecast horizon", and "known-future covariates attend only to each other". Past-only covariates "do not attend to target variates". Forecasts never use "future values of target variates or past-only covariates". — [Timestral report, Sec. 3.2](https://arxiv.org/html/2610.37585)
- The three Paris/Linz models differ on one point. In t0, past covariates x and targets y attend to each other. In TiRex-2 and Timestral, covariates (past included) never read targets. — compare the three sources above.

**Covariate losses**
- t0: "Only target variates are scored. The model also predicts the past covariates, but their outputs are masked out of the loss, so a covariate influences a forecast through attention alone." — [t0, Sec. 4.2](https://arxiv.org/abs/2609.24559). Chronos-2 likewise computes the loss "only on target dimensions". — [Chronos-2](https://arxiv.org/html/2510.15821)

**Packing**
- t0 packs series in 2D (128 variate rows × 8192 steps) with a series-id mask "used both by the attention layers and the loss computation". It credits the packing idea to Toto and the mask to Chronos-2. — [t0, Sec. 4.2](https://arxiv.org/abs/2609.24559)

**Ablations of covariate use**
- **TiRex-2 Table 1 (fev-bench SQL skill, Δ vs full model 45.5 all / 45.19 future-known-cov subset)**: no group attention −9.67 / −18.73. No asymmetric mask −4.35 / −8.05. No future-known covariates −1.87 / −6.59. Forward only (no reverse pass) −1.37 / −4.62. — [TiRex-2](https://arxiv.org/html/2607.01204)
- **t0-alpha, covariates on/off (same checkpoint)**: known-future covariates raise skill "from 36.7 to 43.0 across 30 tasks", with improvements on 19 tasks. Past covariates go "from 32.9 to 35.6", with improvements on 9 tasks. German day-ahead prices: −51% quantile loss with grid forecasts. Rossmann: −43%. But "Eleven of the 30 known-future tasks score worse with covariates" (worst −15%), and on M5 eight covariates change loss by <2%. — [t0, Sec. 5.1](https://arxiv.org/abs/2609.24559)
- **fev-bench covariate-informed slice (42 tasks), skill / win rate** (t0 Table 4): TimesFM-3.0 48.2 / 88.1, Chronos-2 47.0 / 85.0, t0-beta 46.2 / 84.2, TiRex-2 44.8 / 81.1, TabPFN-TS-3 43.3 / 67.4, TabPFN-TS 42.5 / 65.8, TS-ICL 41.9 / 65.6, Toto-2.0-1B 38.9 / 68.4, TiRex (univariate) 38.7, TimesFM-2.5 (univariate) 37.4. Tabular PFNs gain rank on the covariate slice relative to all tasks (TabPFN-TS-3: 43.1 all vs 43.3 cov). Univariate models drop. — [t0, Table 4](https://arxiv.org/abs/2609.24559)
- Chronos-2 Fig. 4: on covariate tasks "ICL delivers the largest gains". On multivariate tasks "ICL provides only modest improvements". Numbers appear only in the bar chart. — [Chronos-2, Sec. 5](https://arxiv.org/html/2510.15821)

**External regression and tabular columns**
- TimesFM 2.5 handles covariates only via external linear regression (`forecast_with_covariates`, XReg) on top of a univariate forecast. — `notes/model_cards.md`; [TimesFM repo](https://github.com/google-research/timesfm). t0 classes this with approaches that "adapt frozen univariate TSFMs to covariates post hoc". — [t0, Sec. 2](https://arxiv.org/abs/2609.24559)
- TabPFN-TS / TabICL: timesteps become rows and covariates become feature columns next to calendar features. There is no cross-series mixing and no lags (model card for TabICL). — `notes/model_cards.md`; [TabPFN-TS, arXiv 2501.02945](https://arxiv.org/abs/2501.02945) [check]
- ApolloPFN ("Time-Aware Prior Fitted Networks for Zero-Shot Forecasting with Exogenous Variables", arXiv 2603.15802, TMLR 06/2026) argues TabPFN-TS "lacks explicit temporal architectural inductive biases". It alternates feature attention across variables with sample attention across time, and adds exogenous dependencies to the prior. — [arXiv 2603.15802](https://arxiv.org/abs/2603.15802) (abstract and search snippets only)
- Moirai any-variate attention (2402.02592): flattens all variates into one sequence with binary attention biases for same/different variate, which makes it permutation equivariant over variates. — [Moirai](https://arxiv.org/abs/2402.02592) [check]

### Inferences
- The principle for slides: covariates are just more rows. Roles are expressed by (1) what is visible in the horizon (only known-future rows), (2) which attention edges exist (covariates never read targets), and (3) which rows enter the loss (targets only). t0 Sec. 4.1 explains why the asymmetric mask is required and is the best teaching text.
- In TiRex-2's ablation, the asymmetric mask is worth more on covariate tasks (−8.05) than having the known-future values at all (−6.59). Without the mask, the model can learn a shortcut through the covariate rows during training, and that may hurt generalization. This reading of the numbers is an inference.
- The t0 result that 11 of 30 known-future tasks get worse makes a good honest slide. Covariate use is learned from synthetic SCMs and is not reliably selective on real data.

### Gaps
- Max variates and categorical covariate handling for TimesFM 3, t0, Timestral and TiRex-2 were not confirmed beyond the model cards (TimesFM 3: 32). I found no categorical encoding description outside Chronos-2.
- No ablation isolates "variate attention vs XReg" on the same backbone.
- Toto's variate attention and Moirai-2's design were not checked this session.

## (C) Synthetic priors that generate covariates from a random DAG / SCM

### Takeaway
Every 2026 covariate-capable TSFM gets nearly all its multivariate and covariate training data from synthetic generators. Real corpora (GIFT-Eval pretrain) are mostly univariate. The recipe: sample base univariate series (GP kernel compositions in the KernelSynth style, AR, ETS, seasonal), couple them through a random lagged DAG with linear or nonlinear edges (plus mixing, cointegration and hand-designed effect families), then randomly assign nodes the roles target, past-only covariate or known-future covariate. Published generator internals are thin. CauKer is the most explicit, TiRex-2 has the only leave-one-coupler-out ablation (each coupler is worth ~2-3 fev-bench skill points), and Chronos-2 shows a synthetic-only model is "only slightly below" the real+synthetic one.

### Cited Findings

**t0 (2609.24559) [preprint]**
- "Causal-graph generators sample structural causal models in which nodes are time series and edges define causal dependencies among them. Nodes are then randomly assigned to targets, past covariates, or known-future covariates." — [t0, Sec. 4.2](https://arxiv.org/abs/2609.24559)
- "Covariate-effect generators build multivariate samples from hand-designed effect families with known ground truth: level shifts and closures, spikes, interactions between covariates, lag and lead responses, and decoy covariates carrying no signal, with both past and known-future covariates." — [t0](https://arxiv.org/abs/2609.24559)
- Corpus sizes (Table 1): GIFT-Eval pretrain 2.97M series / 24.9B steps. Mixing 10M / 21.2B. Kernel composition 10M / 81.9B. Causal graph 1.00M / 22.5B. Covariate effects 0.10M / 0.11B. Draw probabilities for causal graph go 9% → 18% → 36% over steps 0-40k / 40-80k / 80-150k. The multivariate pool goes 10% → 20% → 40%, which "rests on the assumption that leveraging multivariate information is the harder skill, and easier to learn once the behavior of a single series is captured". — [t0, Table 1](https://arxiv.org/abs/2609.24559)
- The report gives no DAG sampling details, edge functions or ablation of the curriculum or of the SCM corpus (from the full text I read).

**TiRex-2 (2607.01204)**
- A mechanism is sampled per sample from {identity, univariate, linear mixing, linear SCM, nonlinear SCM, cointegration, functional}. Linear mixing has a singular-value spectrum "sampled from dominant, uniform, or power-law regimes". Cointegration uses "shared random-walk trends" plus "stationary AR(1) residuals". Linear SCM uses "a random directed acyclic graph with lagged edges". Nonlinear SCM uses "nonlinearities" and "state-dependent coupling". Functional coupling is "monotone, compressive, discretizing, or piecewise-linear". Roles: "partial future observability by truncating future portions of random covariates". Full details are in App. G (not read). Base series: Chronos + KernelSynth-style GP + GIFT-Eval + dysts (model card). — [TiRex-2, Sec. 3.4](https://arxiv.org/html/2607.01204)
- **Leave-one-coupler-out (Table 2, fev-bench all 100 tasks, SQL Δ)**: identity −2.21, functional −2.09, linear mixing −2.05, cointegration −2.12, linear SCM −2.12, nonlinear SCM −2.97. "Removing any single coupler lowers both skill scores by roughly 2–3 points." No run removes all couplers, and there is no covariate-subset breakdown. — [TiRex-2](https://arxiv.org/html/2607.01204)

**Chronos-2 (2510.15821) [preprint]**
- Base generators: AR, ETS, TSI, KernelSynth. "Cotemporaneous" multivariatizers "apply linear or nonlinear transformations at the same time step across time series". "Sequential" ones "induce dependencies across time, generating richer multivariate properties such as lead–lag effects and cointegration". "A subset of variates was randomly designated as known covariates." — [Chronos-2, Sec. 4.2](https://arxiv.org/html/2510.15821)
- Synthetic-only ablation (Sec. 5.4): it "performs only slightly below the version with real data" on Chronos Benchmark II and GIFT-Eval. On fev-bench it gives strong results "though with a larger performance gap". No numbers in the text. — [Chronos-2](https://arxiv.org/html/2510.15821)

**Timestral [preprint]**
- Stage 1 is purely synthetic. "We construct multivariate examples by introducing linear and nonlinear dependencies between base univariate signals". "Some variates in a random subset of multivariate series are assigned the role of past-only or known-future covariates." No graph/SCM description and no ablation. — [Timestral report, Sec. 3.2, 4.1](https://arxiv.org/html/2610.37585); [blog](https://mistral.ai/news/timestral/)

**TimesFM 3**: "real-world and synthetic time-series corpus comprising more than 1 trillion time points". The generators are not described. — [blog](https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/)

**CauKer (2508.02879, ICLR 2026; Huawei Paris Noah's Ark)** (built for classification, reused as a forecasting prior)
- "We randomly generate a directed acyclic graph (DAG)". GP series from the kernel and mean banks are attached "to each of the M root nodes". Each edge "is uniquely associated with a function" drawn from {linear, ReLU, sigmoid, sine, modulo, Leaky ReLU}. Parents are combined "using a randomly initialized linear layer". The composite kernel uses "K−1 randomly sampled binary operations". Mean bank: linear, exponential, and an anomaly mean inserting U(−5, 5) spikes. "A fixed number of node outputs are selected as observed time series variables." — [CauKer](https://arxiv.org/html/2508.02879v2)
- Ablation (Table 1, UCR zero-shot accuracy). Mantis: SCM only 73.49, KernelSynth 77.70, Mean+KernelSynth 78.20, CauKer 78.31. MOMENT: 59.23 / 69.31 / 72.56 / 74.24. SCM alone is worse than kernels alone, and the combination is best. — [CauKer](https://arxiv.org/html/2508.02879v2)
- Synthetic data shows regular scaling from 10K to 10M samples and from 1M to 783M parameters, while real data scales irregularly. — [ICLR 2026 page](https://www.iclr.cc/virtual/2026/poster/10006662)

**Tabular DAG priors (TabPFN, TabICL)**
- TabICLv2: ~35M synthetic tables from random DAGs with 8 function types (MLP, tree ensemble, GP, linear, quadratic, product, ...), up to 100 features. — `notes/model_cards.md` ([arXiv 2602.11139](https://arxiv.org/abs/2602.11139))
- TabPFN (Nature 2025): SCM prior over tabular features. t0 cites it as an example of "pretraining on synthetic data alone". — [Hollmann et al. 2025](https://doi.org/10.1038/s41586-024-08328-6); [t0](https://arxiv.org/abs/2609.24559)
- In these priors the DAG is over features of i.i.d. rows, not over time series. Temporal structure enters only through calendar features at inference (TabPFN-TS / TabICL forecaster). — `notes/model_cards.md`

**Other synthetic-only forecasters**
- ForecastPFN (arXiv 2311.01933, NeurIPS 2023): synthetic-only, trend × seasonality × noise prior. TempoPFN (arXiv 2510.25502): synthetic pretraining of linear RNNs. Both are cited by t0 as synthetic-only alternatives. — [t0 references](https://arxiv.org/abs/2609.24559); [ForecastPFN](https://arxiv.org/abs/2311.01933) [check: prior details]
- Mamba4Cast (arXiv 2410.09385): synthetic-only, ForecastPFN-style prior plus GP. — [arXiv 2410.09385](https://arxiv.org/abs/2410.09385) [check]
- ApolloPFN (2603.15802, TMLR 2026): a PFN prior with "temporal patterns, structural changes, and exogenous dependencies". — [arXiv 2603.15802](https://arxiv.org/abs/2603.15802) (abstract level only)
- TS-ICL (Le Naour, Nabil, Petralia, arXiv 2606.05878): cited by t0 as mixing synthetic recipes. Not read. — [t0 references](https://arxiv.org/abs/2609.24559)

### Inferences
- Common template (inferred across t0, TiRex-2, Chronos-2, Timestral, CauKer): base univariate generators → random (often lagged) DAG coupling with linear or nonlinear edge functions → random role assignment, with known-future obtained by keeping a covariate's future and past-only by truncating it. No paper publishes the full sampling distributions in the main text.
- Evidence that synthetic multivariate data teaches covariate use is indirect. (i) Real pretraining corpora are mostly univariate (t0: "fewer than one series in ten carries more than one target"), yet models gain 6.3 skill points from known-future covariates (t0). (ii) TiRex-2 loses ~2-3 points per removed coupler. (iii) Chronos-2 synthetic-only stays close to the full model. No paper shows "univariate-only pretraining vs + SCM data" on the covariate slice.
- TabICL sits at the extreme end of this axis: a DAG prior with zero time series. Its placement on fev-bench covariate tasks (TabPFN-TS variants 42.5-43.3 skill on the covariate slice, above Toto-2 and univariate TSFMs) suggests a tabular SCM prior already teaches "use the columns", while temporal priors add dynamics. This inference uses TabPFN-TS as a proxy, because TabICL itself is not on fev-bench (model card).

### Gaps
- No exact DAG sampling (node count, edge density, lag distribution) for t0, TiRex-2 or Chronos-2 in the main texts read. TiRex-2 App. G and the Chronos-2 appendix may have them (not read).
- No ablation of the t0 curriculum or of the causal-graph corpus alone.
- No ablation on the covariate subset of "with vs without SCM-generated covariates", which is the experiment the tutorial claim needs most.
- ApolloPFN, TS-ICL, Toto-2 and TabPFN-TS-3 generator details were not read in full.
