Add a Chronos-3 solver to benchmark_tsfm (`~/workspace/benchmarks/tsfm`).

- Start from `solvers/chronos2.py` and keep the same inputs and covariate handling: Chronos-3 takes the same inputs as Chronos-2.
- Load it with `from chronos import Chronos3Pipeline` and `Chronos3Pipeline.from_pretrained("amazon/chronos-3-small", device_map=...)`. It needs `chronos-forecasting>=3.0` in the solver requirements. The margaret env `ml-time-series` already has 3.0.0.
- Its library learns across the series of a batch by default. Pass `cross_learning=False` explicitly: a batch that mixes forecast origins or series would leak the future into the forecast. Keep it as a parameter only if the benchmark already exposes it for Chronos-2.
- Its context goes up to 32768 steps (Chronos-2: 8192). Check the context the objective passes, and do not truncate it below that without reason.
- The tutorial repo has a working wrapper to compare against: `Chronos3` in `~/workspace/2026-neurips-tutorial-tsfm/tsfm_utils.py`.
- Run `benchopt test` for the new solver. Then run a small check on margaret through `--parallel-config` submitit, never a hand-written sbatch. Compare it with Chronos-2 on a few datasets and report the scores and the predict time.
- It belongs with the other new models, in the forecast PR (see the PR order in memory). Ask before opening a separate PR.
