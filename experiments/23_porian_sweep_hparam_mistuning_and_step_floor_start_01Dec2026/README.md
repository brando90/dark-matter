# Experiment 23 (12-01-2026): fixed-recipe mis-tuning on Porian's rw sweep, measured without size extrapolation

As of 12-01-2026.

**Dark-matter question:** why do the tiniest models sit off the scaling curve, and what correction puts them back?

Folder 14 asked whether hyperparameter mis-tuning explains Porian's small-end excess. Its estimator extrapolated a joint law
20x in size, and its synthetic controls failed (0/20 and 3/20). This experiment asks the same question on Porian's rw
hyperparameter sweep, where every width has its own tuned envelope. No extrapolation in size is needed.

Result: **UNRESOLVED (control gate failed)**. Control G1 failed and G2 passed. Read against its rule, the real-data
table gives FAIL: criterion 1 holds and criterion 2 fails. Numbers are in [results.md](results.md).

## Hypothesis

If a recipe holds `(bs, lr, beta2)` fixed across scale, the smallest models get too few steps and a learning rate far
from their own optimum. That makes them sit above the per-width tuned envelope `L_env(w)` more than the large models do,
and an additive step/LR/`beta2` penalty should predict that excess out of sample.

## Data

- `data/data_resolving_discrepancies/experiment_results.pickle.xz`, loaded only through
  `py_src.safe_pickle.load_xz_pickle`.
- The rw `sweep` has 566 configurations at widths 96, 128, 224, 320, 480, 640 and 832 (64, 64, 72, 77, 82, 112 and 95
  configurations). There is one seed per configuration, a constant LR and a short warmup. Width 160 is not in the sweep.
- Seed noise comes from the 42 rw `seed` runs (7 per width at 96–480), taken from
  `experiments/dm2_real_ladders/results/seed_sigma.csv`; 640 and 832 use the 480 sd. `run_real.py` checks that the
  pickle's seed runs reproduce these sds exactly.
- Loss is the last logged `val/loss`. Steps are the last logged `val/loss` index, which is about 1.1 × `max_step`
  (D/N_tied is about 22.0 from logged steps and about 20.0 from `max_step`). Logged steps are used everywhere.
- Counts: `N_e5 = N_nonemb + 0.016594 * (2 * 50432 * width)` is primary. `N_nonemb` and
  `N_tied = N_nonemb + 50432 * width` are reported alongside.

## Method

1. **Envelope.** At each width, `L_env(w)` is the mean of the 3 smallest sweep losses (primary, fixed in advance), with
   the plain minimum reported alongside. Monte Carlo selection-bias correction uses B = 2000 parametric draws
   `y* = y + sd_w * eps`: `bias = mean(theta(y*)) - theta(y)` and `theta_corr = theta(y) - bias`.
2. **Delta_small(variant)** `= mean_{w in 96,128}(L_variant - L_env) - mean_{w in 640,832}(L_variant - L_env)`, with a
   95% percentile interval from the same 2000 draws (the variant's noise is shared with the envelope). The variants are
   `fixed_b64_lr3e3_b95`, `fixed_b128_lr3e3_b99`, and Porian's TS run interpolated in log step at each width's median
   logged sweep token count.
3. **Marginal decomposition.** For each fixed variant, each of step/batch (`bs`), LR and `beta2` is freed in turn with
   the other two held at the variant's values. The gain is the variant's loss minus the bias-corrected minimum of that
   one-factor family. Marginal gains overlap and are not additive.
4. **Held-out fits.** `M_base: E + A n^-alpha` and
   `M_hparam: E + A n^-alpha + C_step (steps/1e4)^-zeta + C_lr (log lr - c0 - c1 log n)^2 + delta_b95 I(beta2 = 0.95)`,
   with `n = N_c / 1e6`. Both are additive, fitted by bounded least squares (`scipy.optimize.least_squares`, 12 fixed
   starts plus one from the `M_base` fit), with `E, A, C_step, C_lr, delta_b95 >= 0` and `zeta > 0`. The tiny-end
   held-out trains on widths 224–832 (438 runs) and predicts 96 and 128 (128 runs). The large-end held-out trains on
   widths 96–480 (359 runs) and predicts 640 and 832 (207 runs).
5. **Bootstrap LRT.** `py_src.two_term_lrt.bootstrap_lr_test` (B = 1000; alpha fast, beta < alpha slow) runs on the
   7-width `fixed_b64_lr3e3_b95` ladder and on the corrected `L_env` ladder, under all three counts.
6. **Controls first (`run_controls.py`).** 40 synthetic 566-run grids per gate on the real design and seed sd; the real
   losses are dropped before anything is computed. G1 is the null: a 1-term `N_e5` law (E 2.0, A 2.8, alpha 0.14) plus
   a width-independent LR/`beta2` penalty (C_lr 0.05 around lr 0.006, delta_b95 0.01), so the true Delta_small is 0. G2
   plants an `M_hparam`-family step/LR penalty scaled so that the smaller of the two fixed variants' noiseless
   Delta_small is +0.30 nats. The task brief asked for a pure 1-term `N_e5` null; the added penalty is
   width-independent, so the true Delta_small stays 0. The QA review ([QA_23.md](QA_23.md)) reports that a strictly pure
   1-term null with the same seeds fails G1 more strongly (17/40 and 19/40); that recomputation is not saved here.
7. **Thresholds (as coded in `run_controls.py` and `run_real.py`; this README was written after the runs).**
   - **G1 (null) passes** iff, for each fixed variant, the 95% interval of Delta_small covers 0 in >= 34/40 replicates,
     and the median bias of the primary (top-3) corrected envelope is within +-0.01 nats at both w96 and w128.
   - **G2 (planted) passes** iff, for each fixed variant, lower bound > 0 and Delta_small >= +0.15 in >= 32/40
     replicates, and `M_hparam` cuts tiny-end held-out RMSE by >= 30% over `M_base` in >= 32/40 replicates.
   - **Criterion 1** holds iff, for each fixed variant, the top-3 Delta_small is > +0.15 nats with lower bound > +0.05.
   - **Criterion 2** holds iff, under the primary `N_e5` count, `1 - RMSE_hparam / RMSE_base >= 30%` on both the tiny-end
     and the large-end held-out splits.
   - **Verdict:** if G1 or G2 fails, **UNRESOLVED (control gate failed)**, and the table is still read conditionally
     (PASS iff both criteria hold, else FAIL). If both gates pass, **PASS** iff both criteria hold, else **FAIL**.

## Run

```bash
cd experiments/23_porian_sweep_hparam_mistuning_and_step_floor_start_01Dec2026
OPENBLAS_NUM_THREADS=1 python3 -P run_controls.py --workers 4      # controls first
OPENBLAS_NUM_THREADS=1 python3 -P run_real.py
OPENBLAS_NUM_THREADS=1 python3 -P diagnostics_posthoc.py --workers 4   # post hoc, does not change the verdict
python3 -P make_run_environment.py
python3 -P report_numbers.py > results/report_numbers.txt
python3 -P check_results_md.py                                     # must exit 0
```

`-P` keeps the working directory off `sys.path`. On this host the system interpreter keeps numpy, scipy and pandas in
user site-packages, which `-I` would hide.

## Files

- `lib23.py`: loader, counts, envelope, Delta_small, marginals, the two models and the held-out harness.
- `run_controls.py`, `run_real.py`, `diagnostics_posthoc.py`, `make_run_environment.py`, `report_numbers.py`,
  `check_results_md.py`.
- `results/`: `controls_G1.csv`, `controls_G2.csv`, `controls_truth.json`, `controls_gates.json`, `real_*.csv`,
  `real_sweep_table.csv.gz`, `real_heldout_predictions.csv.gz`, `real_summary.json`, `posthoc_diagnostics.json`,
  `run_environment.json`, `report_numbers.txt`, `run_log.txt` (timestamps showing the controls finished before the
  real-data run started), and the `*_time.txt` / `*_stdout.txt` logs.
