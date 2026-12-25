# Experiment 25: Calibrated Porian Sweep Envelope and U-Shaped Quadratic Hyperparameter-Mistuning Scaling Law

As of 12-25-2026.

**Project goal link:** Fixes both failures of Experiment 23 (`experiments/23_porian_sweep_hparam_mistuning_and_step_floor_start_01Dec2026/`) — the uncalibrated `w96` null gate `G1` and the misspecified monotone step-floor model `M_hparam` (`4.830` tiny-end RMSE) — and tests whether a convex quadratic log-distance hyperparameter-mistuning law puts fixed-recipe tiny models back onto the single-power-law scaling curve out of sample.

## Design

- **Inputs (read-only):** Porian et al. `experiment_results.pickle.xz` (`566` `rw` sweep runs across 7 widths `w96..w832`, `42` seed runs, and `TS` runs), loaded strictly via `py_src.safe_pickle.load_xz_pickle`.
- **Protocol:** `PREREG.md` committed before real fits; synthetic controls (`G25-1` null envelope calibration, `G25-2` planted excess, `G25-3` quadratic law held-out recovery) run and pass before real data.
- **Scripts:**
  - `lib25.py`: calibrated heteroscedastic envelope estimator (soft-min / quantile / variance-aware) and PSD convex quadratic hyperparameter-mistuning scaling law `M_quad` (`M_quad_diag`, `M_quad_full`, `M_quad_huber`).
  - `run_controls.py`: synthetic control gates.
  - `run_real.py`: real-data sweep analysis, out-of-sample tiny/large/LOWO-CV RMSE, and fixed-recipe excess removal.
  - `test_lib25.py`: deterministic unit tests.
