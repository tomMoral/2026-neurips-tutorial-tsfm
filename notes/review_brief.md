# Brief: literature review on the principles for building a forecasting foundation model

## Context

NeurIPS Paris 2026 tutorial on time series foundation models (TSFMs), in three
parts: forecasting (Paris bike counters), classification with Mantis, and an
EEG foundation model. The audience is ML researchers, mostly not time series
specialists. The forecasting part opens with slides (general intro to time
series and tasks, already drafted), then a hands-on notebook that runs
Chronos-2, TimesFM 3, TiRex-2, Timestral, t0 and TabICL.

The review feeds Acts 3 to 8 of `notes/plan_slides.md`. They replace a
model-by-model tour of design decisions with the principles that became
mainstream for building a TSFM.

Own and partner work to place the findings against:
- our patch-size study (arXiv 2611.02750): the best patch size depends on the
  backbone and the horizon;
- `benchopt/benchmark_tsfm`, the community benchmark the tutorial promotes;
- TabICL (Inria Soda), a tabular foundation model that forecasts with
  calendar features and was pretrained only on a synthetic DAG prior;
- the Paris models: t0 (The Forecasting Company), Timestral (Mistral), Mantis;
- `notes/model_cards.md`, our checked cards of the notebook's models.

## Goal

Identify the concepts that emerged as mainstream for building a forecasting
foundation model in 2024-2026, and say for each one what differs from
foundation models in language and vision. Four topics must be covered:

1. the synthetic prior that generates covariates, based on a random DAG
   (structural causal model) over series;
2. how covariates enter the architecture;
3. the common architecture of recent models, and their training recipe;
4. contiguous patch masking (TimesFM 3) and the related masked-horizon
   objectives.

## Hypothesis

The field converged on one recipe: per-series normalization (often arcsinh),
patch tokens, a transformer that alternates attention over time and across
variates, masked placeholder tokens decoded in one pass over the horizon, a
quantile head with the pinball loss, and training on real corpora mixed with
synthetic data whose multivariate part comes from SCM priors. What sets
forecasting apart from other fields is that the pretext task is the
downstream task, the output is a real-valued distribution, some inputs are
known in the future, series are non-stationary, and real data is scarce.

The review should test this, not assume it: where models disagree, where the
convergence is only within one lab, and which claims are backed by ablations
rather than by leaderboard positions.

## Research strands

1. **Methods in the field.** Architectures and training recipes of the
   2024-2026 TSFMs (Chronos/Bolt/Chronos-2, TimesFM 2.5/3, TiRex/TiRex-2,
   Moirai/Moirai-2, Toto, Sundial, Moment, Timer, TTM, t0, Timestral, Kairos,
   Xihe and others). Which components are shared, with the ablations that
   support each.
2. **The specific ideas.** Masking objectives for forecasting: contiguous
   patch masking, random masking, next-patch prediction, decoupled forecast
   tokens, any-horizon training. Covariate handling: variate attention,
   asymmetric masks, known-future tokens, XReg, tabular columns. Synthetic
   priors: KernelSynth, TSMixup, CauKer, SCM/DAG priors in t0, TiRex-2,
   Chronos-2, and TabPFN-TS / TabICL.
3. **Application domain.** Forecasting practice and evaluation: covariate
   tasks in fev-bench and GIFT-Eval, what the leaderboards show about
   covariates and context length, leakage and decontamination.
4. **Theory.** Prior-fitted networks as approximate Bayesian inference, and
   what a synthetic prior can and cannot teach. In-context learning for
   regression and forecasting. Why direct multi-step decoding beats
   recursive rollout (classical forecasting results). Scaling laws for TSFMs.

## Output

`notes/REVIEW.md` in the structure of the `grant-writing` literature review
(framing, observations as section titles, theory, our own work, open
questions, references with arXiv ids), with the research notes in
`notes/research_notes/TSFM building principles/`. Section 5 becomes "candidate slides
and the claim each one makes" instead of research questions.
