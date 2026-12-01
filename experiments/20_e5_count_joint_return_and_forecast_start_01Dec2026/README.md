# Experiment 20 (12-01-2026): the E5 parameter count inside the additive joint (N, D) law

As of 12-01-2026. Preregistration written before any real fit of this folder (see "Order of work" below for what
records that order; the file is uncommitted when the fits run, so the evidence is the SHA-256 of this README that
`controls.py` and `real_fits.py` store in `results/run_environment.json` before fitting).

Dark matter here means one question: why do the tiniest models sit off the scaling curve, and what correction puts
them back.

## Background

- E5 phase 1 (`../11_e5_embedding_ladder_runs/out/phase1/analysis.json`, primary leg, 30 seed-mean points) measured the
  weight of one unique embedding parameter relative to one body parameter at fixed body size: `c_E5 = 0.016594` under
  the 1-term law M1 (95% set `[0.004845, 0.030552]`) and `0.015667` under M2 (`[0.007238, 0.025568]`).
- Folders 12, 13 and 15 varied `c` on one-dimensional `D = 20 N_tied` slices: `c` drifted to the grid edge `3.0` on
  collinear sizes, and `c = 0` left `D / N_c` 9x to 13x higher on the 5M model than on the 455M model, which flipped
  its residual negative. Folders 14 and 19 fitted the joint `(N, D)` law, but only at `N_tied`.
- DM-2 and folder 12 dropped the 9 smallest Chinchilla architectures (57M to 196M reported) because their runs had
  `D / N > 20`; folder 10 found a +0.087 to +0.110 nat small-end excess on `D / N ~ 20` N-only fits. In the joint law
  on the 234 Chinchilla runs with `D / N_source >= 1` (folder 18), all 9 stay in.
- Nobody has combined the measured `c_E5` with the additive token term `B (D / 1e9)^(-beta)`. This folder does.

## Pre-registered question

When parameter count is fixed externally to `N_e5 = N_nonemb + c_E5 * N_emb` (`c_E5 = 0.016594` from E5 phase 1 M1,
`N_emb` = unique embedding parameters, zero extra free parameters) inside the 5-parameter additive Chinchilla joint law

    L(N_c, D) = E + A * (N_c / 1e6)^(-alpha) + B * (D / 1e9)^(-beta),    E, A, B >= 0   (never multiplicative)

do tiny models return to the large-model joint curve, and does small-to-large joint forecasting match dropping the two
smallest training sizes (`tied_drop2`)?

## Control gate (run first, `controls.py`)

On the four Porian `(N, D)` grids `rw_bc`, `owt2_bc`, `rw_ts`, `owt2_ts` (the exact points of the real run clouds
below), simulate 20 replicates under a planted `e5_c` 5-parameter joint truth and 20 replicates under a planted `tied`
5-parameter joint truth.

- Planted truth parameters: the in-sample fit of that variant (`e5_c` or `tied`) to all points of the real cloud.
  This is the only real-data fit the control script makes; it scores nothing held out. The truth is evaluated at the
  variant's own count (`N_e5` or `N_tied`) and the real `D`.
- Noise: independent Gaussian, sd per width from `../dm2_real_ladders/results/seed_sigma.csv` (the dataset's own seed
  runs), interpolated linearly in log width on log sd between the measured widths 96 to 480 and held at the width-480
  value above 480 (same rule as folder 19's `build_designs.py`). Random generator
  `numpy.random.default_rng([20261201, grid index, truth index, replicate])`.
- Each replicate is scored with the same largest-third size holdout as the real data (below) for `e5_c`, `tied` and
  `tied_drop2`.

**The gate passes iff, on every one of the four grids:**
- G1: under the planted `e5_c` truth, `RMSE(e5_c) < RMSE(tied)` in `>= 16/20` replicates;
- G2: under the planted `e5_c` truth, the median over replicates of `RMSE(e5_c) - RMSE(tied_drop2)` is `<= +0.005` nats;
- G3: under the planted `tied` truth, `RMSE(tied) - RMSE(e5_c) >= 0.005` nats in `<= 4/20` replicates.

If any control fails on any grid, the real-data result is reported as **`UNRESOLVED (control gate failed)`** and no
real-data verdict is claimed (the real numbers are still printed, labelled descriptive).

## Pass/fail rule (real data, `real_fits.py`)

**`PASS (E5 COUNT + JOINT TERM RESTORES FORECAST)`** iff all three hold (largest-third size holdout, pooled RMSE in nats):

1. Across the four Porian `(dataset, schedule)` run clouds `rw_bc`, `owt2_bc`, `rw_ts`, `owt2_ts`, `e5_c` has lower
   RMSE than `tied` on `4/4` clouds, and the median over the four clouds of `RMSE(tied) - RMSE(e5_c)` is `>= 0.005`.
2. Across the same four clouds, the median of `RMSE(e5_c) - RMSE(tied_drop2)` is `<= +0.005` (the bar folder 13 failed
   at +0.049).
3. On `chinchilla_clean234`, `RMSE(e5_c) - RMSE(tied) <= +0.002`.

Otherwise **`FAIL`**, naming each condition that broke. The primary Porian BC clouds are the 100-run clouds; the
99-run check, the Chinchilla `2 * Embedding Parameters` and `c = 0.015667` (M2) counts, and the `c_E5` interval ends
are report-only and do not enter the verdict.

## Data (five run clouds)

| run cloud | source | points | distinct sizes |
|---|---|---|---|
| `porian_rw_bc`, `porian_owt2_bc` | Porian et al., `base`, `short` warmup, `chinchilla` (cosine) decay: every run, final validation loss at its final token count. Check: drop runs with `D / N_tied < 1`. | 100 each (99 in the check) | 16 widths, 96 to 1504 |
| `porian_rw_ts`, `porian_owt2_ts` | `tuned`, `short`, `const`: the validation curve read at `D / N_tied in {5, 10, 20, 40, 80}` by log-step interpolation, exactly folder 14's `ladder(ds, "TS", k)`; must equal folder 19's `design_{rw,owt2}.csv` (checked) | 65 each | 16 widths |
| `chinchilla_clean234` | `../dm2_real_ladders/data/epoch_research_svg_extracted_data.csv` matched to `chinchilla_model_parameters.csv` (DM-2's `chinchilla_points`), runs with `D / N_source >= 1.0`, `D = FLOP / (6 N_source)` | 234 | 43 architectures (9 with `N_reported < 200M`, 37 runs) |

Porian is loaded only through `py_src.safe_pickle.load_xz_pickle` (975 runs). `N_nonemb` is DM-2's
`porian_counts(width, depth)`. Porian is untied with `V = 50432`, so unique `N_emb = 2 V w`.

## Variants (parameter count fed to the same 5-parameter law)

| variant | Porian count | Chinchilla count (`Emb` = the table's `Embedding Parameters`) |
|---|---|---|
| `e5_c` (primary) | `N_nonemb + 0.016594 * 2 V w` | `N_nonemb + 0.016594 * Emb` |
| `nonemb` | `N_nonemb` | `N_nonemb` |
| `tied` | `N_nonemb + V w` | `N_nonemb + Emb` (DM-2 `N_total`) |
| `untied` | `N_nonemb + 2 V w` | `N_nonemb + 2 Emb` |
| `tied_drop2` | `tied`, fitted after dropping the 2 smallest training sizes | same |

Report-only sensitivity variants: `e5_c_m2` (`c = 0.015667`), `e5_c_lo` (`c = 0.004845`), `e5_c_hi` (`c = 0.030552`), and
on Chinchilla `e5_c_emb2x` (`N_nonemb + 0.016594 * 2 Emb`).

## Fitter

Unweighted least squares in nats on `L`, by variable projection: for fixed `(alpha, beta)` the coefficients
`(E, A, B) >= 0` are a non-negative least-squares solve. Starts: a 12 x 12 log-spaced grid of `(alpha, beta)` on
`[0.05, 2.0]`; the 4 best grid points are polished by Nelder-Mead on `(log alpha, log beta)` with the projected
coefficients, then by L-BFGS-B on all five parameters with `E, A, B >= 0` and `alpha, beta in [0.02, 3.0]`. The lowest
sum of squares wins. One fit per (cloud, variant, training set); no fit sees a held-out point.

## Scores

(a) **Largest-third size holdout (primary).** With `m` distinct sizes (sorted by `N_tied`), train on the smallest
`m - ceil(m / 3)` sizes and predict every point of the rest: 10 training / 6 held-out widths on Porian, 28 / 15
architectures on Chinchilla. `tied_drop2` trains on training sizes 3 to `m - ceil(m / 3)`. Report pooled RMSE (all
held-out points) and macro-RMSE (`sqrt` of the mean over held-out sizes of each size's mean squared error), with
1,000-draw paired bootstrap 95% percentile intervals that resample held-out sizes (each with all its points) with
replacement, the same draws for every variant (seed 20261201).

(b) **Rolling-origin size backtests.** For every `k` from 6 to `m - 1`, train on the `k` smallest sizes and predict each
larger size; one table entry per (`k`, target size) is the RMSE over that size's points. `tied_drop2` is defined only for
`k >= 8` (at least 6 training sizes). Entries are binned by `N_tied(target) / N_tied(largest training size)` into
`1-3x`, `3-10x`, `>=10x`; report per bin and variant the median entry RMSE, and the median paired gain
`RMSE(tied) - RMSE(e5_c)` with wins/losses.

(c) **Small-end reverse joint residual.** Fit each variant on the large sizes only and report the mean signed residual
`observed - predicted` (nats) on the held-out tiny sizes, per size and pooled over points: Porian fit on `width >= 288`
(held out: widths 96, 128, 160, 224); Chinchilla fit on `N_reported >= 200M` (held out: the 9 architectures under 200M)
and folder 10's upper-80% rule (hold out the smallest `round(0.2 m)` sizes). On 43 architectures `round(0.2 * 43) = 9`,
so folder 10's split is the same 9 architectures; it is reported once with that note. This answers the "return to the
curve" half of the question descriptively; it does not enter the verdict.

## Order of work

1. This README (question, gate, rule) is written before any fit.
2. `controls.py` (gate) runs and writes `results/controls.csv` and `results/gate.json`.
3. `real_fits.py` runs the five clouds and writes `results/*.csv` and `results/verdict.json`; the verdict function reads
   `gate.json` and returns `UNRESOLVED (control gate failed)` if the gate failed.
4. `report_numbers.py > results/report_numbers.txt`, then `results.md`, then `check_results_md.py` (must exit 0).

## Files and rerun

```bash
cd experiments/20_e5_count_joint_return_and_forecast_start_01Dec2026
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -P controls.py --workers 4
python3 -P real_fits.py --workers 4
python3 -P report_numbers.py > results/report_numbers.txt
python3 -P check_results_md.py
```

`-P` (no script directory on `sys.path`) is used instead of `-I` because pandas lives in user site-packages on the run
host. `e20lib.py` holds data loading, counts and the fitter; `test_e20lib.py` checks the fitter on a noiseless planted
law and the TS clouds against folder 19's design files.
