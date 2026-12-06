# Architectures and training recipes of forecasting TSFMs (2024-2026)

Scope: shared design of recent forecasting foundation models, component by component, with the ablations behind each choice. Researched 2026-12-02. Facts already in `notes/model_cards.md` (Chronos, Bolt, Chronos-2, TimesFM 2.5/3, TiRex, TiRex-2, Timestral, t0-gamma, TabICL) are taken as verified and cited to the card. Everything else is cited to the primary source read in this session. Tags: [preprint] = not peer reviewed as far as the source states. [check] = number, venue or detail not confirmed on the primary source in this session (from memory or a secondary source).

Abbreviations: CPM = contiguous patch masking. MTP = multi-token (multi-patch) prediction. AR = autoregressive.

## Q1. Which models use which component?

### Takeaway
By late 2026 the dominant recipe is: per-series causal standardization (increasingly followed by arcsinh), non-overlapping patches of 16 to 32 steps embedded with a missing-value mask by a residual MLP, a transformer stack (decoder-style causal time attention in most models) that alternates time attention with attention across variates, a horizon decoded in one pass from masked placeholder tokens, and a quantile head trained with the pinball loss. Every item has notable exceptions: TiRex/TiRex-2 are recurrent, Chronos-2 is encoder-only, Sundial uses a flow-matching head, Kairos and Moirai-1 vary the patch size, and TabICL/TS-ICL drop patches altogether.

### Cited Findings

**Component table (2024-2026).** "card" = `notes/model_cards.md`.

| Model (date, org) | Backbone | Norm | Patch in/out | Variates | Horizon decoding | Head / loss | Size |
|---|---|---|---|---|---|---|---|
| Lag-Llama (Oct 2023, Morgan Stanley/ServiceNow/Mila et al. [check]) | decoder-only LLaMA | robust scaling [check] | none, lag features as tokens [check] | univariate | AR sampling | Student-t NLL [check] | 2.4M (t0 report Fig. 2) |
| TimeGPT-1 (Oct 2023, Nixtla) | encoder-decoder transformer [check] | not disclosed | not disclosed | exogenous supported [check] | not disclosed | conformal intervals [check] | not disclosed |
| TimesFM 1.0 (Oct 2023, ICML 2024, Google) | decoder-only, 20 layers, d=1280 | per-patch RevIN-style [check] | 32 / 128 | univariate | AR over 128-step output patches | MSE (+quantile heads in release) [check] | 17M/70M/200M |
| Chronos (Mar 2024, Amazon) | T5 encoder-decoder | mean scaling + uniform quantization into 4094 bins | 1 step / 1 step | univariate | AR token sampling | cross-entropy over bins | 8M-710M (card) |
| Moirai-1 (Feb 2024, ICML 2024, Salesforce) | masked encoder | instance norm | 8 to 128 by frequency, 5 projections | any-variate attention (flattened) | one pass, [mask] tokens | mixture of Student-t, NB, log-normal, low-var normal; NLL | 14M/91M/311M |
| Moment (Feb 2024, ICML 2024, CMU) | T5 encoder, masked reconstruction [check] | RevIN [check] | 8 [check] | univariate | linear head on encoder | MSE reconstruction [check] | 40M-385M [check] |
| TTM (Jan 2024, NeurIPS 2024, IBM) | TSMixer MLP-mixer, no attention [check] | RevIN [check] | adaptive patching [check] | channel mixing in decoder fine-tuning [check] | direct | MSE [check] | ~1M [check] |
| Timer / Timer-XL (Oct 2024, Tsinghua) | decoder-only, TimeAttention over flattened variate x time tokens with Kronecker mask | none needed in ERA5 exp. | 96 or 24 | multivariate via TimeAttention | AR next-patch | MSE | 84M ckpt |
| Time-MoE (Sep 2024, ICLR 2025 [check]) | decoder-only sparse MoE | RevIN [check] | point-wise tokens [check] | univariate | AR, multi-resolution heads [check] | Huber [check] | up to 2.4B [check] |
| Moirai-MoE (Oct 2024, Salesforce) | decoder-only, token-level MoE (32 experts, top-2) | instance norm | 16, single projection | univariate [check] | AR next-patch | mixture NLL | 11M/86M active of 117M/935M |
| Chronos-Bolt (Nov 2024, Amazon) | T5 encoder-decoder | instance standardization | 16 / 64 | univariate | direct 64, then rollout | 9 quantiles, pinball | 9M-205M (card) |
| Sundial (Feb 2025, Tsinghua) | decoder-only, Pre-LN, RoPE, FlashAttention, KV cache | two-stage instance norm | 16 | univariate | AR with multi-patch prediction | TimeFlow (flow matching head, AdaLN conditioning), samples | "sundial-base-128m" |
| Toto 1.0 (Jul 2024 / May 2025, Datadog) | decoder-only, 11:1 time:variate attention blocks | causal patch-wise scaling (Welford) | 64 | multi-target | AR next-patch | Student-t mixture; NLL + Cauchy robust loss | 151M |
| TiRex (May 2025, NeurIPS 2025, NX-AI) | xLSTM (12 sLSTM blocks) | standard scaling | 32 / 32 | univariate | masked future patches through the state (CPM) | 9 quantiles, pinball | 35M (card) |
| TimesFM 2.5 (Sep 2025, Google) | decoder-only | per-patch running RevIN | 32 / 128 | univariate (+XReg) | AR over 128-step patches | mean + 9 quantiles, 30M continuous quantile head | 200M (card) |
| Kairos (Sep 2025, NeurIPS 2026 poster [check]) | encoder + learnable forecast tokens via cross-attention | not read | mixture-of-size (router over nested granularities) | channel-independent | multi-patch decoder (J=2) | not read | 10M/23M/53M |
| Chronos-2 (Oct 2025, Amazon) | T5 encoder-only, alternating time and group attention | standardization + arcsinh | 16 / 16 | past and known-future covariates, cross-series | one pass, placeholder future patches | 21 quantiles, pinball | 120M (card) |
| Xihe (Oct 2025, Ant Group) | HIBA: non-causal intra-block + causal inter-block attention | instance norm | 8 | univariate | multi-head direct {96, 768} | 9 quantiles | 9.5M-1.5B |
| TempoPFN (Oct 2025, Hutter group [check]) | linear RNN (GatedDeltaProduct) | not read | not read | univariate | parallel | not read | not read |
| Moirai 2.0 (Nov 2025, Salesforce) | decoder-only | instance norm on first 30% | single size (value not given) | univariate, covariates dropped | AR multi-quantile decoding + MTP | 9 quantiles, pinball | 11.4M/87.1M/305M |
| Toto 2.0 (May 2026, Datadog + CMU) | decoder-only, alternating causal time and full variate attention | causal scaler + arcsinh | 32 | multi-target | CPM one pass, block decoding for long horizons | 9 quantiles, pinball | 4M to 2.5B |
| TiRex-2 (Jul 2026, NX-AI) | xLSTM (mLSTM/sLSTM) + grouped variate attention, asymmetric mask | RevIN + arcsinh, binary bypass | 32 / 32 | past + future covariates | one pass, max 320 | quantiles, pinball at every step | 82.5M (card) |
| TimesFM 3 (Aug 2026, Google) | decoder-only, causal time + full variate attention | iterative RevIN + optional detrending | 32 / 64 | past + future, up to 32 | CPM one pass, stitched | 9 quantiles | 330M (card) |
| t0-alpha/beta/gamma (Sep 2026, TFC Paris) | decoder-style, 2 time : 1 variate | causal standardization + arcsinh | 32 / 32 | future covariates, multi-target | CPM one pass up to 1024, then multi-path rollout | 5 quantiles (alpha), monotone softplus increments | 102M / 256M |
| Timestral (Oct 2026, Mistral Paris) | causal transformer + decoupled forecast tokens | causal per-patch loc/scale + arcsinh | 32 / 32 | past + future covariates | direct 1024 per block | 21 quantiles, non-crossing | 5M-209M (card) |
| TabICL forecaster (2026, Inria Soda) | tabular ICL transformer | inside regressor | none, rows = timesteps | covariates as columns | all rows at once | 999 internal quantiles | ~28M (card) |

Sources per row: Moirai-1 [arXiv 2402.02592](https://arxiv.org/abs/2402.02592); Moirai-MoE [arXiv 2410.10469](https://arxiv.org/abs/2410.10469); Moirai 2.0 [arXiv 2511.11698](https://arxiv.org/abs/2511.11698) [preprint]; TimesFM 1 [arXiv 2310.10688](https://arxiv.org/abs/2310.10688); Sundial [arXiv 2502.00816](https://arxiv.org/abs/2502.00816); Toto 1 [arXiv 2505.14766](https://arxiv.org/abs/2505.14766) [preprint] (the t0 report cites the earlier [arXiv 2407.07874](https://arxiv.org/abs/2407.07874)); Toto 2.0 [arXiv 2605.20119](https://arxiv.org/abs/2605.20119) [preprint]; TiRex [arXiv 2505.23719](https://arxiv.org/abs/2505.23719); TiRex-2 [arXiv 2607.01204](https://arxiv.org/abs/2607.01204); Timer-XL [arXiv 2410.04803](https://arxiv.org/abs/2410.04803); Kairos [arXiv 2509.25826](https://arxiv.org/abs/2509.25826), NeurIPS 2026 listing [neurips.cc](https://neurips.cc/virtual/2026/poster/153129) [check]; Xihe [arXiv 2510.21795](https://arxiv.org/abs/2510.21795) [preprint]; TempoPFN [arXiv 2510.25502](https://arxiv.org/abs/2510.25502) [preprint]; t0 [arXiv 2609.24559](https://arxiv.org/abs/2609.24559) [preprint]; TimesFM 3 [Google blog, 31 Aug 2026](https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/); Lag-Llama [arXiv 2310.08278](https://arxiv.org/abs/2310.08278) [check details]; TimeGPT [arXiv 2310.03589](https://arxiv.org/abs/2310.03589) [check details]; Moment [arXiv 2402.03885](https://arxiv.org/abs/2402.03885) [check details]; TTM [arXiv 2401.03955](https://arxiv.org/abs/2401.03955) [check details]; Time-MoE [arXiv 2409.16040](https://arxiv.org/abs/2409.16040) [check details]. Rows marked [check] were not re-read in this session.

**Per-component details from primary sources**

- *Normalization.* Causal statistics are now explicit in several reports. t0 standardizes inputs with running statistics from y1:t, then applies arcsinh, and scales targets with statistics frozen at the forecast origin T, "so the model must predict any change of level or spread over the horizon itself" — [t0 report, Sec. 4.1, Eq. 2](https://arxiv.org/abs/2609.24559). t0 credits Chronos-2 for popularizing arcsinh: "which compresses heavy tails while staying linear near zero. Chronos-2 popularized it for time series" — [t0 report, Sec. 4.1](https://arxiv.org/abs/2609.24559). Toto 2.0 added an arcsinh term to its causal scaler — [Toto 2.0](https://arxiv.org/abs/2605.20119). Toto 1 uses causal patch-wise instance normalization with Welford's algorithm and a clipping bound κ=10 — [Toto](https://arxiv.org/abs/2505.14766). Moirai 2.0 computes normalization statistics only on the first 30% of each training series and uses the remaining 70% for the causal task, with z-score filtering of outlying samples — [Moirai 2.0, Sec. 3](https://arxiv.org/abs/2511.11698). Sundial uses non-parametric two-stage instance normalization — [Sundial](https://arxiv.org/abs/2502.00816). Chronos (2024) is the outlier, with mean scaling then quantization into 4094 bins — card.
- *Patching.* t0 states that "Chronos-2 and Toto keep a single patch size, which is now the common practice", contrasting with Moirai's frequency-dependent sizes — [t0 report, Sec. 2](https://arxiv.org/abs/2609.24559). Moirai-1 maps frequency to patch size (yearly/quarterly 8, monthly 8/16/32, weekly/daily 16/32, hourly 32/64, minute 32/64/128, second 64/128), with five input and five output projections — [Moirai, Sec. 3](https://arxiv.org/abs/2402.02592). Moirai-MoE replaced these with a single projection and patch size 16 — [Moirai-MoE](https://arxiv.org/abs/2410.10469). Toto went from 64 (v1) to 32 (v2) — [Toto 2.0](https://arxiv.org/abs/2605.20119). Patches carry a missing-value mask in nearly all reports (TimesFM, Bolt, TiRex, Xihe, Moirai 2.0, Sundial, t0). t0 adds a within-patch time index channel and a learned role embedding (target, past covariate, known-future covariate), and uses no timestamp or frequency feature — [t0 report, Sec. 4.1](https://arxiv.org/abs/2609.24559).
- *Backbone.* t0 summarizes: "Most TSFMs are transformers whose attention runs along the time axis. The TiRex line is the exception" — [t0 report, Sec. 2](https://arxiv.org/abs/2609.24559). Common transformer details in 2025-2026 reports: pre-norm RMSNorm, SwiGLU, RoPE on the time axis only, QK-norm (t0) or PerDimScale (Toto 2.0), no positional encoding on the variate axis to keep permutation equivariance — [t0 report, Sec. 4.1](https://arxiv.org/abs/2609.24559); [Toto 2.0](https://arxiv.org/abs/2605.20119). Toto 2.0 replaces AdamW with NorMuon for matrix parameters — [Toto 2.0](https://arxiv.org/abs/2605.20119).
- *Variate attention.* "TSFMs with covariate support add a second attention along the variate axis, decoupled from the first. Chronos-2, TiRex-2, and TimesFM-3.0 all alternate the two" — [t0 report, Sec. 2](https://arxiv.org/abs/2609.24559). Ratios differ: Toto 1 uses 11:1 time:variate blocks, chosen by hyperparameter search — [Toto](https://arxiv.org/abs/2505.14766); t0 uses 2:1 — [t0 report, Table 2](https://arxiv.org/abs/2609.24559); Timestral 209M has one time-variate block every four — card; Chronos-2 and TimesFM 3 alternate — card. The alternative is flattening variates into one sequence: Moirai-1 any-variate attention with binary same/different-variate biases — [Moirai](https://arxiv.org/abs/2402.02592); Timer-XL TimeAttention with a Kronecker mask — [Timer-XL](https://arxiv.org/abs/2410.04803). Asymmetric masks so covariates do not read targets: TiRex-2, t0 ("avoids a two-hop future information leakage that the alternating attention would otherwise open"), Timestral — [t0 report, Sec. 4.1](https://arxiv.org/abs/2609.24559); card.
- *Horizon decoding.* Three regimes coexist. (a) AR next-patch with long output patches: TimesFM 1/2.5 (32 in, 128 out), Sundial, Moirai-MoE, Moirai 2.0 (AR multi-quantile decoding: 9 quantiles expanded to 81 candidates and collapsed back, "a beam search with depth 2") — [Moirai 2.0, Alg. 1](https://arxiv.org/abs/2511.11698). (b) Direct one-pass with masked placeholders: Moirai-1, Chronos-2, and the CPM family (TiRex, TiRex-2, Toto 2.0, TimesFM 3, t0) — [t0 report, Sec. 4.2](https://arxiv.org/abs/2609.24559): "contiguous patch masking strategy introduced by TiRex and adopted since by TiRex-2, Toto-2, and TimesFM-3.0". t0 blanks spans of 1 to 16 patches but keeps a next-patch loss at every boundary — same source. (c) Learned forecast tokens reading an encoded context: Timestral (DHF), Kairos multi-patch decoder — card; [Kairos](https://arxiv.org/abs/2509.25826). Beyond the native horizon everybody rolls out: Chronos-2 and t0 follow one path per quantile and reduce, Toto 2.0 feeds back the median — [t0 report, Sec. 4.3](https://arxiv.org/abs/2609.24559).
- *Output head.* "Most models now emit quantiles at fixed levels instead. The Chronos family, TiRex-2, and Toto-2 ... all belong to this group. Quantiles are simpler and cheaper ... but they are marginal, one per horizon step. Predicting sample paths is still advantageous where the joint structure across steps matters" — [t0 report, Sec. 2](https://arxiv.org/abs/2609.24559). Toto 2.0 replaced its Student-t mixture by a 9-level quantile head because the mixture was "numerically unstable at scale" (qualitative, no ablation) — [Toto 2.0](https://arxiv.org/abs/2605.20119). Non-crossing by construction is now explicit in t0 (lowest level then softplus increments) and Timestral — [t0 report, Sec. 4.1](https://arxiv.org/abs/2609.24559); card. t0 weights the pinball loss per level to approximate CRPS by a rectangle rule — same source, Eq. 3. Distributional/generative holdouts: Moirai-1 (4-component mixture), Moirai-MoE (mixture NLL), Toto 1 (Student-t mixture), Sundial (flow matching), Lag-Llama (Student-t) [check].
- *Sizes.* Most released forecasting TSFMs sit at 10M to 350M parameters. Exceptions: Xihe-max 1.5B — [Xihe](https://arxiv.org/abs/2510.21795); Toto 2.0 up to 2.5B — [Toto 2.0, Table 1](https://arxiv.org/abs/2605.20119); Time-MoE 2.4B [check]. The t0 report's Fig. 2 spans 2.4M (Lag-Llama) to 2.45B (Toto-2.0-2.5B) — [t0 report, Fig. 2](https://arxiv.org/abs/2609.24559).

### Inferences
- The hypothesis of the brief holds as a description of the *2026 covariate-capable models* (Chronos-2, TiRex-2, TimesFM 3, Toto 2.0, t0, Timestral), less so of the field as a whole: Moirai 2.0 (Nov 2025) is univariate and AR, Kairos is channel-independent, Sundial keeps a generative head.
- "Decoder-only vs encoder-only" is losing meaning. With CPM, a causal decoder reads masked future placeholders in one pass, which is functionally close to Chronos-2's encoder over placeholders. The t0 report makes this point explicitly ("the two types of models blur under contiguous patch masking") — [t0 report, Sec. 2](https://arxiv.org/abs/2609.24559).

### Gaps
- Lag-Llama, TimeGPT, Moment, TTM and Time-MoE details are from memory and marked [check]. Not re-read in this session.
- Kairos normalization and loss, TempoPFN head and patching, and Moirai 2.0 patch size were not in the read text.

## Q2. Which choices are backed by published ablations, and which only by leaderboard position?

### Takeaway
Ablation support is real but uneven, and almost always within a single lab's own model. The best-supported claims are: quantile loss over parametric likelihood (Moirai 2.0), CPM over naive multi-patch or AR training (TiRex), variate/group attention for covariate tasks (TiRex-2, Chronos-2, Moirai-1), synthetic multivariate couplings for covariate benchmarks (TiRex-2), long output patches (TimesFM 1), and adaptive patching (Kairos, Moirai-1). Arcsinh normalization, the time:variate ratio, NorMuon, and CPM in TimesFM 3/Toto 2.0 rest on qualitative arguments or leaderboard results.

### Cited Findings

**Normalization**
- No standalone arcsinh ablation found. TiRex-2 ablates only its binary-aware scaler bypass: −0.13 ± 0.12 skill on fev-bench, within noise — [TiRex-2, Table 1](https://arxiv.org/abs/2607.01204). Chronos-2 and t0 justify arcsinh qualitatively (t0 Sec. 4.1) — [t0](https://arxiv.org/abs/2609.24559).
- Toto 1 Fig. 3B ablates causal normalization (held-out NLL). The text says removing it "performs poorly". Values are in Appendix E and were not read — [Toto](https://arxiv.org/abs/2505.14766).
- Timer-XL reports results on ERA5 without normalization (0.168/0.310 MSE/MAE vs PatchTST 0.175/0.319), suggesting that normalization is not always needed in a homogeneous domain — [Timer-XL, Table 2](https://arxiv.org/abs/2410.04803).

**Patching and patch size**
- TimesFM 1 (Fig. 3c): input patch 16 and 32 best on Monash (70M), error rises at both ends of 8-128; p=32 trains almost twice as fast as p=16 — [TimesFM](https://arxiv.org/abs/2310.10688).
- TimesFM 1 (Fig. 3b): on ETT 512-step forecasts, MAE decreases monotonically as output patch length grows from 8 to 128 — [TimesFM](https://arxiv.org/abs/2310.10688).
- Moirai-1 (Table 7, Monash normalized MAE): default 0.655; w/o multi patch size 1.156 (largest drop); w/o patch-size constraints 0.720 — [Moirai](https://arxiv.org/abs/2402.02592). Moirai-MoE then *dropped* multi patch sizes: single projection + MoE + decoder-only 0.65 vs multi-projection masked encoder 0.78 (Table 3, Monash MAE, small) — [Moirai-MoE](https://arxiv.org/abs/2410.10469). Patch 16 best in Moirai-MoE's sweep (Fig. 8, no values).
- Kairos (GIFT-Eval MASE, full 0.738): fixed patch P=32 0.761; standard RoPE 0.767; single-patch AR decoding 0.753 — [Kairos](https://arxiv.org/abs/2509.25826).
- Xihe (Table 1, GIFT-Eval MASE/CRPS): full 0.718/0.497; uniform block size 0.729/0.505; standard attention 0.736/0.507 — [Xihe](https://arxiv.org/abs/2510.21795).
- Our study: encoder-only models "consistently benefit from smaller patches" on 97 GIFT-Eval tasks; decoder-only show a U-shape with an intermediate optimum; the best decoder patch size grows with horizon; encoder gains from context saturate beyond 2048; decoders are cheaper, encoders reach the best accuracy — [Yehya et al., arXiv 2611.02750](https://arxiv.org/abs/2611.02750) [preprint].

**Backbone family**
- TiRex (Table 1, GIFT-Eval CRPS/MASE overall): sLSTM-only 0.411/0.647; transformer backbone 0.422/0.662; mLSTM-only 0.457/0.718; seed noise ±0.002/±0.004. Gap is largest on long horizons (CRPS 0.325 vs 0.342) — [TiRex, Table 1](https://arxiv.org/abs/2505.23719). Same-data Chronos-Bolt-B: 0.454/0.670 — same table.
- TiRex-2: sLSTM-only vs mixed mLSTM/sLSTM −0.26 ± 0.17 skill, near noise — [TiRex-2, Table 1](https://arxiv.org/abs/2607.01204).
- Moirai-MoE Table 3: masked encoder → decoder-only alone 0.78 → 0.75 ("modest"), "the major gains stem from leveraging experts" (→ 0.65); decoder-only at 50k steps matches masked encoder at 100k (Fig. 4) — [Moirai-MoE](https://arxiv.org/abs/2410.10469).
- Moirai 2.0 Table 2 (GIFT-Eval MASE/CRPS): Moirai 1 small 0.946/0.65; decoder-only, old data 0.929/0.647; new corpus 0.85/0.58 — [Moirai 2.0](https://arxiv.org/abs/2511.11698). Most of the "decoder-only" gain here comes with data and loss changes.
- Timer-XL Table 5 (ERA5-MS MSE): PatchTST (CI encoder) 0.176; UniTST (CD encoder) 0.170; Timer (CI decoder) 0.169; Timer-XL (CD decoder) 0.166 — [Timer-XL](https://arxiv.org/abs/2410.04803). Small differences, one dataset.
- Our study is the only controlled encoder vs decoder comparison at matched data and compute found: neither dominates; the answer depends on horizon and budget — [arXiv 2611.02750](https://arxiv.org/abs/2611.02750).
- Sundial Fig. 9: Pre-LN beats Post-LN, RoPE improves zero-shot, FlashAttention and KV cache cut memory 14.8% and inference time 43.6% (figure only) — [Sundial](https://arxiv.org/abs/2502.00816).

**Variate attention**
- TiRex-2 Table 1 (fev-bench SQL skill, 6 seeds, full 45.5): no group attention −9.67 (−18.73 on future-covariate subset); no asymmetric mask −4.35 (−8.05); no future-known covariates −1.87 (−6.59); no reverse pass −1.37 (−4.62) — [TiRex-2](https://arxiv.org/abs/2607.01204). On GIFT-Eval (mostly univariate), removing group attention costs only +0.0018 MASE (Table 7) — same source.
- Chronos-2 Sec. 5.2: in-context learning via group attention gives "only modest gains over univariate inference" on multivariate tasks, "the largest gains ... on tasks with covariates" (Figs. 3-4, values not in text) — [Chronos-2](https://arxiv.org/abs/2510.15821).
- t0 Table 4/5: covariate lift measured by running the same checkpoint with and without covariates (method borrowed from Chronos-2) — [t0 report, Sec. 5](https://arxiv.org/abs/2609.24559).
- Moirai-1 Table 7: w/o any-variate attention 0.904 vs 0.655 — [Moirai](https://arxiv.org/abs/2402.02592).
- Timer-XL Table 6 (EPF covariates): causal covariate mask 0.302/0.262 vs non-causal 0.316/0.273 — [Timer-XL](https://arxiv.org/abs/2410.04803).
- No ablation found for the time:variate ratio (Toto's 11:1 was picked by HPO; t0's 2:1 and Timestral's 3:1 are stated without ablation).

**Horizon decoding / masking**
- TiRex Table 1 (GIFT-Eval CRPS/MASE overall, long, short): CPM 0.411/0.647, long 0.325/0.450, short 0.455/0.696; naive multi-patch 0.424/0.662, short-term worse (0.475/0.718); no multi-patch (next-token + AR) 0.445/0.704, long-term worse (0.370/0.518). "only CPM enables strong long-term performance without degrading short-term performance" — [TiRex](https://arxiv.org/abs/2505.23719).
- Moirai 2.0 Table 2: + AR multi-quantile decoding 0.744/0.553 → 0.736/0.533; + random masking (50% of input patches) worsened to 0.772/0.56; + MTP 0.739/0.527 — [Moirai 2.0](https://arxiv.org/abs/2511.11698).
- Kairos: single-patch AR decoding 0.753 vs multi-patch decoder 0.738 MASE — [Kairos](https://arxiv.org/abs/2509.25826).
- Xihe: single output head {96} 0.748/0.537 vs two heads {96, 768} 0.718/0.497 — [Xihe, Table 1](https://arxiv.org/abs/2510.21795).
- TimesFM 3 and Toto 2.0 adopt CPM with no reported ablation. Google's blog cites "latency, compounding error accumulation, and computational cost" of AR decoding, no numbers — [Google blog](https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/); [Toto 2.0](https://arxiv.org/abs/2605.20119). Toto 2.0 tuned CPM span cmax=16 and probability pmax=0.4 vs TiRex's 5 and 0.25 by sweep — same source.

**Output head / loss**
- Moirai 2.0 Table 2: switching distribution loss → quantile loss: 0.85/0.58 → 0.744/0.553, "the largest single improvement" — [Moirai 2.0](https://arxiv.org/abs/2511.11698).
- Moirai-1 Table 7: w/o mixture distribution 0.740 vs 0.655 (i.e. a richer distribution beat a single one, within NLL training) — [Moirai](https://arxiv.org/abs/2402.02592).
- Sundial Table 3 (avg MSE on 6 LTSF datasets): TimeFlow 0.290, MSE 0.296, diffusion 0.314; MSE wins on ETTh1 and Weather — [Sundial](https://arxiv.org/abs/2502.00816). Small margins, point metric on a classic benchmark.
- Toto 2.0 dropped the mixture head on stability grounds, without an ablation — [Toto 2.0](https://arxiv.org/abs/2605.20119).
- TiRex-2 argues pinball at every output step gives up to an (L−1)-fold denser gradient signal than horizon-only supervision (argument, not ablation) — [TiRex-2](https://arxiv.org/abs/2607.01204).

**Size / scaling**
- TimesFM 1 Fig. 3a: error falls monotonically with FLOPs over 17M, 70M, 200M — [TimesFM](https://arxiv.org/abs/2310.10688).
- Moirai 2.0 Table 1: small 0.728/0.516, base 0.732/0.525, large 0.743/0.530: "Counterintuitively, increasing the number of parameters degrades performance", attributed to limited data — [Moirai 2.0](https://arxiv.org/abs/2511.11698).
- Chronos-2: 28M lags 120M by "as little as 1% points" skill on GIFT-Eval (Fig. 8a) — [Chronos-2](https://arxiv.org/abs/2510.15821).
- Xihe: CRPS and MASE fall monotonically from 9.5M to 1.5B — [Xihe](https://arxiv.org/abs/2510.21795).
- Toto 2.0: BOOM CRPS rank 7.17 (4M) → 5.53 (22M) → 4.26 (313M) → 3.96 (1B) → 3.88 (2.5B); no fitted exponents; one non-monotonic point on TIME (313M beats 1B) — [Toto 2.0, Fig. 1](https://arxiv.org/abs/2605.20119).
- Sundial: Large reaches 15.38% lower converged training loss than Small (Fig. 6) — [Sundial](https://arxiv.org/abs/2502.00816).
- Timestral 5M vs 209M: GIFT-Eval MASE 0.705 vs 0.658 (vendor) — card.

### Inferences
- The most robust single ablation-backed shift is to the quantile/pinball head (Moirai 2.0 large gain, plus the Toto line abandoning mixtures). It is a within-lab result in each case, but two labs (Salesforce, Datadog) moved in the same direction independently, and Toto 2.0 has Salesforce's Gerald Woo and Chenghao Liu as co-authors, so the two are not fully independent.
- CPM has one strong ablation (TiRex) and was then adopted by four other labs without re-ablation. Its spread is diffusion of an idea backed by one table plus leaderboard success.
- Scaling evidence conflicts: Moirai 2.0 sees negative returns above 11M at fixed data, while Xihe and Toto 2.0 see monotone gains to 1.5-2.5B with much larger corpora (Toto 2.0: 5T points). The consistent reading is that model size pays only when data scales with it, which both camps state.
- Variate attention matters for covariate tasks and barely for univariate ones (TiRex-2 −18.7 vs −9.7 vs +0.0018 MASE on GIFT-Eval). That fits the leaderboards: GIFT-Eval rarely separates multivariate from univariate models, fev-bench's covariate subset does.

### Gaps
- Exact values of Chronos-2 Fig. 8 and Toto 1 Fig. 3B / Appendix E were not readable.
- No ablation of arcsinh alone and none of the time:variate attention ratio was found.
- t0 reports no architecture ablations of its own (grep of the full text finds only the Chronos-2-style covariate ablation and context/missingness studies).
- Chronos 1 ablations (vocabulary size, KernelSynth share ~10%, TSMixup) are from memory, figure numbers [check] — [Chronos, arXiv 2403.07815](https://arxiv.org/abs/2403.07815).

## Q3. Where do models disagree, and is the convergence across labs or within one lab?

### Takeaway
Convergence is real across labs on the head (quantiles), the token (single-size patches with masks, 16-32 steps), and the decoding (masked placeholders in one pass), and on alternating time/variate attention for covariate models. Disagreements persist on the backbone (recurrent vs attention, encoder vs decoder), on the time:variate ratio, on patch size adaptivity, on joint vs marginal outputs, and on whether size helps.

### Cited Findings
- **Quantile heads, across labs**: Amazon (Bolt, Chronos-2), NX-AI (TiRex, TiRex-2), Google (TimesFM 2.5/3), Salesforce (Moirai 2.0), Datadog (Toto 2.0), Ant (Xihe), TFC (t0), Mistral (Timestral) — table above. Holdouts: Sundial (flow matching, Tsinghua) — [Sundial](https://arxiv.org/abs/2502.00816).
- **Patch 32 as default**: TimesFM, TiRex, TiRex-2, Toto 2.0, t0, Timestral, TimesFM 3 use 32 in; Chronos-2, Bolt, Moirai-MoE and Sundial use 16; Xihe uses 8; Toto 1 used 64 — table above. Adaptive patching survives in Kairos (mixture-of-size, ablation-backed) — [Kairos](https://arxiv.org/abs/2509.25826).
- **Recurrence vs attention**: NX-AI's TiRex line and TempoPFN (linear RNN, synthetic only) — [TempoPFN](https://arxiv.org/abs/2510.25502) — vs everyone else. TiRex argues state-tracking matters for long horizons and cites the transformer's TSF shortcomings (DLinear) — [TiRex](https://arxiv.org/abs/2505.23719). TiRex-2 adds attention for the variate axis, so even the recurrent line uses attention across variates — [TiRex-2](https://arxiv.org/abs/2607.01204).
- **Encoder vs decoder**: Chronos-2 (encoder-only, no rationale given in the text read) — [Chronos-2](https://arxiv.org/abs/2510.15821) vs Timer-XL's argument that "encoder-only designs are incompatible with causal forecasting" and that next-token prediction has "a higher performance ceiling" — [Timer-XL](https://arxiv.org/abs/2410.04803) vs Moirai-MoE/Moirai 2.0 moving from encoder to decoder for training efficiency — [Moirai-MoE](https://arxiv.org/abs/2410.10469). Our patch study finds encoders more accurate and decoders cheaper — [arXiv 2611.02750](https://arxiv.org/abs/2611.02750).
- **Joint vs marginal outputs**: t0 notes quantiles are marginal and sample paths remain preferable "where the joint structure across steps matters" — [t0 report, Sec. 2](https://arxiv.org/abs/2609.24559). Sundial argues parametric losses (MSE, quantile) cause "mode collapse and over-smoothed predictions" — [Sundial](https://arxiv.org/abs/2502.00816).
- **Within-lab lineages**: Toto 2.0 cites TiRex for CPM and t0 cites TiRex and Toto 2.0; Chronos-2's encoder design is reused in t0 ("The encoder is adapted from Chronos-2"), and t0's figure layout follows Chronos-2 Fig. 1 — [t0 report, Sec. 4](https://arxiv.org/abs/2609.24559). Tsinghua (Timer, Timer-XL, Sundial) stays decoder-only/generative. Salesforce went encoder (Moirai) → decoder MoE → decoder quantile.
- **Rollout policy beyond native horizon**: multi-path per quantile (Chronos-2, Bolt, t0, Moirai 2.0's 81 candidates) vs median feedback (TimesFM 2.5, Toto 2.0, Timestral) — [t0 report, Sec. 4.3](https://arxiv.org/abs/2609.24559); card.

### Inferences
- The convergence is cross-lab but recent (2025-2026) and partly produced by shared benchmarks (GIFT-Eval, fev-bench) and by copying the leader. Few of the adopted choices were re-ablated by the adopter. Shared authors (Salesforce-Datadog) and explicit borrowing (t0 from Chronos-2, TiRex, Toto) mean "independent rediscovery" is the wrong frame.
- Our patch-size result gives a mechanism for one disagreement: encoder-only Chronos-2 uses 16, decoder-style models settle on 32, consistent with "encoders prefer small patches, decoders have an intermediate optimum".

### Gaps
- No controlled cross-lab comparison of recurrent vs attention backbones at matched data, other than TiRex's own Table 1.

## Q4. Training recipe: data mixes, stages, curricula, compute

### Takeaway
Real public corpora (Chronos corpus, LOTSA / GIFT-Eval Pretrain) mixed with TSMixup-style convex mixtures and KernelSynth Gaussian-process series is the 2024-2025 baseline. In 2025-2026, multivariate and covariate data became mostly synthetic (SCM/coupling generators), training gained a long-context second stage, and synthetic-only pretraining became competitive (Chronos-2-Synth, TempoPFN, Timestral stage 1, TabICL). Compute is modest: t0-alpha used 4 H100 for 28 h.

### Cited Findings
- **TimesFM 1**: Google Trends ~0.5B points, Wiki pageviews ~300B, 3M synthetic series (piecewise linear, ARMA, sine/cosine), 80% real / 20% synthetic. Removing synthetic data hurts Monash (Fig. 3d) — [TimesFM](https://arxiv.org/abs/2310.10688).
- **Moirai-1**: LOTSA, 27,646,462,733 observations; w/o LOTSA 0.809 vs 0.655 (Table 7); w/o packing 0.785 — [Moirai](https://arxiv.org/abs/2402.02592).
- **Moirai 2.0**: ~36M series, ~295B observations: GIFT-Eval Pretrain 3.25M/230B, Chronos-Mixup 30M/63B, KernelSynth 1M/1.02B, Salesforce telemetry ~2.15M/1.48B; 100k steps, batch 256; new corpus alone improved MASE 0.929 → 0.85 — [Moirai 2.0](https://arxiv.org/abs/2511.11698).
- **Sundial**: TimeBench >1 trillion points, ~0.05% synthetic (KernelSynth), includes ERA5 — [Sundial](https://arxiv.org/abs/2502.00816).
- **Toto 1**: ~2.36T points, 1.59T non-repeated non-synthetic, ~43% Datadog observability metrics — [Toto](https://arxiv.org/abs/2505.14766). **Toto 2.0**: 5.04T points for ≥313M models; base mix 42.5% observability + 57.5% synthetic (TempoPFN generators); public data excluded from pretraining and used at 45% in the 2.5B-FT fine-tuning mix; 600.5k steps, batch 64, context 4096, 32 variates per sample — [Toto 2.0](https://arxiv.org/abs/2605.20119).
- **TiRex**: 47.5M series (Chronos + TSMixup ~30M, GP synthetic ~15M, GIFT-Eval pretrain ~2.5M), augmentations amplitude modulation, censoring, spikes; removing all augmentation CRPS 0.411 → 0.430 — card; [TiRex, Table 1](https://arxiv.org/abs/2505.23719).
- **TiRex-2**: same univariate base plus dysts at 1%, multivariate samples (1-12 variates) built on the fly by couplers (linear mixing, linear/nonlinear SCM, cointegration, functional). Each coupler's removal costs ~2-3 fev-bench SQL points (nonlinear SCM −2.97), GIFT-Eval effects "mostly within seed variance" (Table 2). 700k steps on 22 H100, then long-context post-training at 8192 — [TiRex-2](https://arxiv.org/abs/2607.01204).
- **Chronos-2**: real univariate data (Chronos + GIFT-Eval Pretrain), synthetic univariate (TSI, TCM, AR, ETS, KernelSynth), all multivariate data synthetic via "multivariatizers" (card). Stage 1 context 2048 with few output patches, stage 2 context 8192 with more output patches (Sec. 3.3). Chronos-2-Synth (synthetic only) "only slightly below" on Chronos Bench II and GIFT-Eval, larger gap on fev-bench (Fig. 8b). Long-context post-training helps "particularly on GIFT-Eval" (Fig. 8c) — [Chronos-2](https://arxiv.org/abs/2510.15821).
- **t0-alpha**: five corpora (Table 1): GIFT-Eval pretrain rebalanced 2.97M series/24.9B steps (ERA5 and CMIP6 removed); TSMixup-style mixing 10M/21.2B; kernel composition 10M/81.9B; causal-graph SCMs with past and future covariates 1M/22.5B; covariate effects 0.1M/0.11B. Curriculum: multivariate pool (SCM + covariate effects) gets 10% of draws for steps 0-40k, 20% for 40-80k, 40% for 80-150k, on the stated assumption that multivariate skill "is easier to learn once the behavior of a single series is captured". 2D packing (variate × time, 128 × 8192). 4 H100 80GB, 150k steps, 28 h, 5.4 × 10^11 observed time steps, AdamW 3e-4, cosine — [t0 report, Sec. 4.2, Table 1](https://arxiv.org/abs/2609.24559). No ablation of the curriculum is reported.
- **Timestral**: stage 1 purely synthetic at context 8192, stage 2 real + synthetic at 4x longer context — card.
- **Moirai-MoE**: LOTSA, 16 A100 40GB, 50k (small) / 250k (base) steps, batch 1024 — [Moirai-MoE](https://arxiv.org/abs/2410.10469).
- **Xihe**: ~325B points from LOTSA, Chronos subsets and KernelSynth-like data; quality-aware mixing favoring predictable datasets — [Xihe](https://arxiv.org/abs/2510.21795). Kairos PreSTS: >300B points, real datasets split into five predictability tiers with more predictable tiers sampled more — [Kairos](https://arxiv.org/abs/2509.25826).
- **TempoPFN**: synthetic only (SDEs, GPs, audio synthesis), claims top-tier zero-shot on GIFT-Eval, fev-bench, Chronos-ZS — [TempoPFN](https://arxiv.org/abs/2510.25502) [preprint].
- **TimesFM 3**: >1 trillion real + synthetic points; generators and stages undisclosed — [Google blog](https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/).
- **Decontamination** is now an explicit recipe step: t0-beta excludes every fev-bench dataset; TiRex-2 releases separate decontaminated checkpoints; Moirai 2.0 uses "non-leaking" GIFT-Eval Pretrain; Toto excluded GIFT-Eval overlaps — [t0 report, Sec. 5](https://arxiv.org/abs/2609.24559); card; [Moirai 2.0](https://arxiv.org/abs/2511.11698); [Toto](https://arxiv.org/abs/2505.14766).

### Inferences
- Two clean patterns emerge. Univariate base = real corpora + TSMixup + KernelSynth (Chronos recipe, reused by TiRex, Moirai 2.0, t0, Xihe). Multivariate/covariate skill = synthetic coupling of univariate series (Chronos-2 multivariatizers, TiRex-2 couplers, t0 SCM and covariate-effect generators, Timestral nonlinear combinations). TabICL's DAG prior is the tabular-domain version of the same idea.
- The evidence that SCM-type data helps is solid for covariate benchmarks (TiRex-2 Table 2) and weak or null on univariate GIFT-Eval. This matches the variate-attention ablations.
- Compute is far below LLM scale: a competitive 100M model (t0-alpha) needs ~112 H100-hours. Data volumes are in the 10^11-10^12 point range, but heavily repeated and synthetic.

### Gaps
- No published ablation of curricula (t0) or of the stage-1-synthetic-only schedule (Timestral, no paper yet).
- GPU-hours for Chronos-2, TimesFM 3, Toto 2.0 not reported in the sources read.

## Q5. Differences from LLM and vision foundation models, as stated by the papers

### Takeaway
Papers name a handful of explicit differences: continuous values with no vocabulary, output patches longer than input patches, direct multi-step decoding instead of next-token sampling, quantile/distribution outputs, a second (variate) axis that LLMs lack and that is permutation-equivariant, 2D packing, causal normalization to avoid future leakage, and data scarcity making scaling less reliable. Most also stress that they borrow the LLM toolbox (decoder-only, RoPE, RMSNorm, SwiGLU, packing, Muon).

### Cited Findings
- "Unlike in NLP, there is no well defined vocabulary or grammar for time-series"; letting output patches be longer than input patches is "quite different from LLMs" — [TimesFM](https://arxiv.org/abs/2310.10688).
- "A patch is the closest analogue to the token of a language model, with one major difference: language tokens are discrete, whereas time series typically hold continuous values" — [t0 report, Sec. 2](https://arxiv.org/abs/2609.24559).
- Packing: "Language model packing fills one axis ... t0 packs in two dimensions" (variate × time), idea originating from Toto — [t0 report, Sec. 4.2](https://arxiv.org/abs/2609.24559).
- Variate attention uses no positional encoding "to remain permutation equivariant since variates carry no natural order" — [t0 report, Sec. 4.1](https://arxiv.org/abs/2609.24559).
- Sundial: discrete bucket quantization (Chronos) causes "out-of-vocabulary issues, coarse prediction intervals, and long contexts"; parametric losses cause mode collapse; generative modeling of continuous tokens is the answer — [Sundial](https://arxiv.org/abs/2502.00816).
- Timer-XL frames decoder-only next-token prediction as the LLM recipe that should transfer — [Timer-XL](https://arxiv.org/abs/2410.04803). TiRex instead argues transformers "often fall short of expectations in time series forecasting" and favors state-tracking recurrence — [TiRex](https://arxiv.org/abs/2505.23719).
- Chronos-2 says recent approaches "primarily borrow architectural concepts from LLMs" — [Chronos-2](https://arxiv.org/abs/2510.15821). Toto 2.0 frames its goal against NLP scaling (Kaplan et al.) without a quantitative comparison — [Toto 2.0](https://arxiv.org/abs/2605.20119).
- Moirai 2.0: bigger is worse at fixed data, "a mismatch between model capacity and data availability" — [Moirai 2.0](https://arxiv.org/abs/2511.11698).
- Streaming: TiRex-2 notes constant cost per new patch for its recurrent state vs O(L) per patch for a transformer with KV cache — [TiRex-2](https://arxiv.org/abs/2607.01204).
- Chronos (2024) is the counterexample that tested "forecasting as language modeling" literally, with an unchanged T5 and a 4096-token vocabulary — card; [Chronos](https://arxiv.org/abs/2403.07815).

### Inferences
- The pretext task is the downstream task (next-patch or masked-horizon forecasting), which no paper frames as a contrast with LLMs explicitly, but follows from every loss above: there is no separate fine-tuning stage for the core task, and most releases have none.
- The causal-normalization constraint (statistics frozen at T, t0 Eq. 2) has no LLM analogue and is a good slide-level example of what is specific to forecasting.

### Gaps
- No paper found that compares TSFM and LLM scaling exponents quantitatively. Toto 2.0 reports ranks, not fitted laws.
- Vision foundation models are barely discussed in these papers (Chronos-2 cites ViViT-style factorized attention, t0 cites ViT scaling in references only).
