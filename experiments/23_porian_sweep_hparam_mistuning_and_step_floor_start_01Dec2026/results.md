# Experiment 23 results (12-01-2026): fixed-recipe mis-tuning on Porian's rw sweep

As of 12-01-2026.

**Status:** The null control failed, so the verdict is **UNRESOLVED (control gate failed)**. Conditional on that failed
gate, fixed `(bs, lr, beta2)` recipes leave the tiniest Porian rw models +0.23 to +0.52 nats above their own tuned sweep
envelope compared with the largest ones, and Porian's TS heuristic shows no detectable excess against this envelope
(-0.045, interval up to +0.048). The additive step/LR/`beta2` penalty does not predict the off-optimum runs out of
sample.

**Dark-matter question:** why do the tiniest models sit off the scaling curve, and what correction puts them back?

## Verdict

**UNRESOLVED (control gate failed).** G1 (null) failed and G2 (planted penalty) passed. Read against its rule anyway, the
real-data table gives **FAIL**:

- Criterion 1 holds for both fixed variants.
- Criterion 2 fails on both held-out ends.

Every real-data number below is conditional on a control design that did not pass.

## Controls (run first; `results/run_log.txt` shows them finishing at 10:56:39 PST, before the real-data run started at 10:57:30 PST)

There were 40 replicates per gate on the real 566-run design, with independent Gaussian noise at the seed sd of each
width. The primary envelope is the bias-corrected top-3 mean.

| Gate | Requirement | Observed | Pass |
|---|---|---|---|
| G1 coverage, `fixed_b64_lr3e3_b95` | 95% interval of Delta_small covers 0 in >= 34/40 | 28/40 | no |
| G1 coverage, `fixed_b128_lr3e3_b99` | same | 30/40 | no |
| G1 envelope bias, w96 | median within +-0.01 nats | -0.048 (min envelope -0.055) | no |
| G1 envelope bias, w128 | median within +-0.01 nats | -0.005 (min envelope -0.009) | yes |
| G2 detection, `fixed_b64_lr3e3_b95` | lower bound > 0 and Delta_small >= +0.15 in >= 32/40 | 40/40 (median +0.309, truth +0.300) | yes |
| G2 detection, `fixed_b128_lr3e3_b99` | same | 40/40 (median +0.441, truth +0.425) | yes |
| G2 tiny-end held-out | `M_hparam` cuts RMSE >= 30% over `M_base` in >= 32/40 | 40/40 | yes |

The planted G2 penalty has `C_step` = `C_lr` = 0.0718, zeta 0.6, `lr_opt` = 0.012 at n = 1 with slope -0.25, and
delta_b95 0.01. As report-only figures, the large-end held-out cut is at least 30% in 40/40 G2 replicates, and the
tiny-end cut is at least 30% in 33/40 G1 replicates.

**Why G1 fails (post hoc, `diagnostics_posthoc.py`, D1).** At w96 the seed sd is 0.0619 nats, five times the w128 sd
(0.0120). The seven w96 seeds run from 5.0814 to 5.2265, so this is a real spread, not one outlier. With that noise, and
many configurations tied near the optimum in the null truth, the parametric bootstrap built around the observed losses
under-corrects the selection bias of the min and top-3 estimators. The corrected envelope sits too low and Delta_small
is pushed up. Rerunning G1 on the same seeds with the w96 sd set to the w128 sd gives coverage 34/40 and 36/40 and a w96
median bias of -0.005, which would pass. This diagnostic was chosen after the failure was seen and does not change the
verdict.

## Real data

The data are 566 sweep runs and 42 seed runs, with B = 2000 bootstrap draws. Steps are the last logged `val/loss`
index.

| Width | Configurations | N_nonemb | N_tied | N_e5 | D/N_tied (`max_step`) | D/N_tied (logged) | Seed sd | Top-3 raw | Top-3 bias | L_env (top-3, corrected) | Min corrected | Best configuration |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 96 | 64 | 331,776 | 5,173,248 | 492,455 | 20.011 | 22.017 | 0.0619 | 5.108 | -0.0499 | 5.158 | 5.176 | bs 16, lr 0.024, beta2 0.99 |
| 128 | 64 | 1,048,576 | 7,503,872 | 1,262,814 | 20.079 | 22.000 | 0.0120 | 4.801 | -0.0048 | 4.805 | 4.795 | bs 32, lr 0.024, beta2 0.99 |
| 224 | 72 | 4,300,800 | 15,597,568 | 4,675,717 | 19.997 | 22.000 | 0.0050 | 4.345 | -0.0007 | 4.346 | 4.343 | bs 64, lr 0.012, beta2 0.99 |
| 320 | 77 | 12,533,760 | 28,672,000 | 13,069,356 | 20.018 | 22.000 | 0.0034 | 4.044 | -0.0006 | 4.044 | 4.035 | bs 64, lr 0.006, beta2 0.99 |
| 480 | 82 | 33,177,600 | 57,384,960 | 33,980,994 | 20.007 | 22.000 | 0.0019 | 3.775 | -0.0002 | 3.775 | 3.770 | bs 128, lr 0.006, beta2 0.99 |
| 640 | 112 | 76,185,600 | 108,462,080 | 77,256,792 | 20.007 | 22.000 | 0.0019 | 3.538 | +0.0000 | 3.538 | 3.539 | bs 128, lr 0.003, beta2 0.99 |
| 832 | 95 | 178,913,280 | 220,872,704 | 180,305,829 | 20.010 | 21.998 | 0.0019 | 3.313 | -0.0000 | 3.313 | 3.311 | bs 256, lr 0.003, beta2 0.95 |

The best lr falls from 0.024 at widths 96 and 128 to 0.003 at 640 and 832, and the best bs rises from 16 to 256.

### Criterion 1: direct zero-extrapolation excess (holds)

All entries are nats, with 95% bootstrap intervals.

| Variant | Delta_small (top-3 envelope) | Delta_small (min envelope) | Criterion 1 (> +0.15, lower bound > +0.05) |
|---|---|---|---|
| `fixed_b64_lr3e3_b95` | +0.228 [+0.191, +0.324] | +0.224 [+0.192, +0.337] | holds |
| `fixed_b128_lr3e3_b99` | +0.522 [+0.478, +0.617] | +0.518 [+0.481, +0.631] | holds |
| TS (report only) | -0.045 [-0.087, +0.048] | -0.049 [-0.085, +0.060] | not part of the rule |

Gap to the top-3 envelope per width, `L_variant - L_env` (logged steps for the fixed variants in parentheses):

| Width | `fixed_b64_lr3e3_b95` | `fixed_b128_lr3e3_b99` | TS |
|---|---|---|---|
| 96 | +0.355 (869) | +0.575 (429) | -0.092 |
| 128 | +0.257 (1,254) | +0.484 (627) | -0.028 |
| 224 | +0.075 (2,618) | +0.122 (1,309) | -0.029 |
| 320 | +0.032 (4,818) | +0.044 (2,409) | -0.016 |
| 480 | +0.033 (9,636) | +0.003 (4,818) | -0.018 |
| 640 | +0.056 (18,205) | -0.000 (9,108) | -0.017 |
| 832 | +0.099 (37,070) | +0.016 (18,535) | -0.013 |

The `fixed_b64_lr3e3_b95` gap is U-shaped: bs 64 is too large for the smallest widths and too small for the largest. That
large-end gap (+0.099 at w832) lowers its Delta_small.

TS sits at or below the sweep envelope at every width. At w96 it is 0.092 below, using lr 0.013 and bs 20, a
configuration that is not on the sweep grid. So Porian's TS heuristic leaves no detectable residual tiny-model
mis-tuning against this envelope. TS was interpolated in log step at the median sweep logged token count (D/N_tied about
22.0).

### Marginal decomposition of Delta_small

Each factor is freed alone from the variant's values; entries are nats, with 95% intervals. The gains overlap and are not
additive.

| Variant | Step/batch (`bs`) | LR | `beta2` |
|---|---|---|---|
| `fixed_b64_lr3e3_b95` | +0.010 [-0.040, +0.106] | +0.237 [+0.177, +0.329] | -0.050 [-0.053, +0.051] |
| `fixed_b128_lr3e3_b99` | +0.384 [+0.311, +0.475] | +0.239 [+0.162, +0.330] | -0.014 [-0.014, +0.064] |

For bs 64 the excess is LR mis-tuning: lr 0.003 is about 8x below the small-width optimum. For bs 128, step/batch
starvation (429 and 627 logged steps at w96 and w128) adds to the same LR term. `beta2` explains nothing. Its negative
point estimates come from the min bias correction at w96 inside a two- or three-member family (3 at bs 64, 2 at bs 128).

### Criterion 2: `M_hparam` vs `M_base` held-out RMSE (fails)

Entries are RMSE in nats, with the reduction as `1 - RMSE_hparam / RMSE_base`.

| Held-out | Count | Train / test runs | `M_base` | `M_hparam` | Reduction | Train RMSE base / hparam |
|---|---|---|---|---|---|---|
| tiny end (predict 96, 128) | N_e5 (primary) | 438 train / 128 test | 0.194 | 4.830 | -2395.6% | 0.173 / 0.169 |
| large end (predict 640, 832) | N_e5 (primary) | 359 train / 207 test | 0.140 | 0.149 | -6.2% | 0.196 / 0.167 |
| tiny end | N_nonemb | 438 train / 128 test | 0.210 | 4.801 | -2190.8% | 0.173 / 0.169 |
| large end | N_nonemb | 359 train / 207 test | 0.139 | 0.152 | -9.8% | 0.196 / 0.169 |
| tiny end | N_tied | 438 train / 128 test | 0.205 | 5.364 | -2515.7% | 0.173 / 0.170 |
| large end | N_tied | 359 train / 207 test | 0.151 | 0.171 | -13.0% | 0.197 / 0.168 |

Criterion 2 needs at least a 30% cut on both ends and fails on both, under every count.

The tiny-end blow-up is an unidentified step term. The fixed-start optimum puts zeta at its bound of 5.0 with
`C_step` = 3e-06. That reaches training RMSE 0.169, the lowest found. Inside the training widths such a steep term matters only for
their lowest-step runs, and it explodes at the 429-step runs of w96.

Post hoc diagnostic D2 refit from 60 random starts. All 60 land within 1e-4 of their best training RMSE (0.1692), and
all predict the tiny end at 0.180 to 0.180. Removing the step term entirely also gives 0.180. That is a 6.9% cut over
`M_base`, still far below 30%.

The deeper problem is misspecification, shown by D3 (loss against bs at lr 0.003, beta2 0.99). Loss rises monotonically
with bs at widths 96 and 128 (5.3418 at bs 16 to 5.7335 at bs 128 at w96). At w832 it falls with bs up to 256 (3.6055 at
bs 16, 3.3139 at bs 256). A single monotone `C_step (steps/1e4)^-zeta` term cannot express "too few steps" at small
widths and "batch too small" at large widths together. In-sample, `M_hparam` lowers RMSE only from 0.173 to 0.169, far
above the seed sd.

### Bootstrap LRT (B = 1000; alpha fast, beta < alpha slow)

| Ladder (7 widths) | Count | T | p | Second term detected | Two-term fit collapsed |
|---|---|---|---|---|---|
| `fixed_b64_lr3e3_b95` | N_e5 | 0.000 | 1.000000 | no | yes |
| `fixed_b64_lr3e3_b95` | N_nonemb | 0.000 | 1.000000 | no | yes |
| `fixed_b64_lr3e3_b95` | N_tied | 15.394 | 0.026973 | yes | no |
| L_env (top-3, corrected) | N_e5 | 0.272 | 0.291708 | no | no |
| L_env (top-3, corrected) | N_nonemb | 0.000 | 1.000000 | no | yes |
| L_env (top-3, corrected) | N_tied | 24.381 | 0.006993 | yes | no |

All 1000 refits were used in every test. A second N term is detected only under the tied count, and there it is detected
on the tuned envelope as well as on the fixed recipe. That the tied-count detection survives on the tuned envelope is
consistent with folder 15's convention dependence, subject to the caveats here: this test has no synthetic control gate
in this experiment, it fits seven points under homoscedastic noise although the seed sd varies 32x across widths (0.0619
at w96, 0.0019 at w480-832), and the w96 envelope point is biased low (G1). These seven-point tests assume additive
constant-sd Gaussian noise, and the loss range here (3.31 to 5.51 on the two tested ladders) is wide, where folder 17
found the test over-rejects under multiplicative noise.

## What this does and does not show

- **Shown (descriptively, conditional on a failed null gate):** at matched logged D/N (about 22), the two fixed recipes
  sit 0.23 and 0.52 nats further above their own width's tuned envelope at widths 96–128 than at 640–832. The intervals
  exclude the criterion threshold. The step/LR mis-tuning is large enough to account for a fixed-recipe bend of the
  same order as folder 15's `BC 20N` excess (+0.52 to +0.75 nats). This uses no size extrapolation.
- **Not shown:** that the bend is calibrated. G1's null coverage was 28/40 and 30/40, so the intervals are too narrow
  at w96, and the corrected envelope is biased about 0.05 nats low there. Also not shown: that an additive penalty
  predicts it. Criterion 2 fails on both ends, and the post hoc refits reach only a 6.9% cut.
- **TS:** its Delta_small of -0.045 has an interval containing 0 (up to +0.048), and TS is at or below the envelope at
  every width, partly using `(bs, lr)` pairs off the sweep grid. Conditional on the failed G1 gate (the w96 envelope is
  biased low and its intervals under-cover), this suggests that TS's tied/untied tiny-end excess in folder 15 is not
  explained by tuning left on the table relative to this sweep. Folder 14 is itself unresolved, so no claim about it is
  made here.
- **Assumptions:** one seed per configuration. Seed sd comes from TS-like seed runs, which are at D/N about 20 for
  widths 96 and 128 but about 200 for 224–480 (`seed_sigma.csv` tpp), and the 480 sd is reused at 640 and 832.
  Bootstrap noise is independent across runs. The bias correction is applied once and held fixed inside the bootstrap.
- **Order of work:** before the controls ran I inspected the real sweep. I printed the run counts, the per-width
  minimum, median and maximum losses, and both fixed variants' losses and steps, to confirm the design. No real-data fit
  was run before the controls. The control truths, the primary envelope (top-3), the fit starts and bounds, and the gate
  code were written before the controls ran. There is no separate committed preregistration; the rule is the one in the
  task brief.

## Run record

- Every number here comes from executed Python CPU fits and bootstrap calculations (numpy, scipy, pandas); none is a
  model's reading or estimate. Execution details are in [run_environment.json](results/run_environment.json).
- Host: skampere1.stanford.edu, with 4 worker processes and OPENBLAS_NUM_THREADS=1.
- Software: Python 3.12.3 (the repo pin is >=3.11,<3.12).
- Compute: 115.5 CPU seconds in total (0.032 CPU-core-hours).
- Every table entry and headline statistic, plus the D3 losses, the TS w96 setting, the held-out step-term fit, the
  `seed_sigma.csv` tpp values and the `run_log.txt` timestamps, is regenerated by `report_numbers.py` into
  `results/report_numbers.txt`, and `check_results_md.py` checks this file against it. Not checked: the w96 seed range
  (5.0814 to 5.2265, read from the pickle and not saved under `results/`) and folder 15's +0.52 to +0.75 nats
  (quoted from `experiments/15_e4_porian_lrt_both_counts/results.md`).
- Model, effort and harness: Claude Code, model Opus 5.5 (`claude-opus-5-5`). The reasoning-effort setting is not
  visible to the agent in this session, so it is reported as unknown. The files were left uncommitted for a separate QA
  pass (done 12-01-2026: Gemini 4 Carbon medium via the Antigravity CLI, PASS WITH FIXES; committed to main in d1d38a9).

## QA response (12-01-2026)

As of 12-01-2026. The QA review is in [QA_23.md](QA_23.md) (Antigravity CLI, Gemini 4 Carbon, medium effort; PASS WITH
FIXES). Findings 1, 2, 3, 4, 5 and 7.1 were applied to this file, `README.md`, `report_numbers.py`,
`check_results_md.py`, `experiments/README.md` and `experiments/RESULTS.md`. No computed number or verdict changed, and
no experiment was re-run. No finding was judged wrong. One item was left on purpose: the `run_controls.py` docstring
still says `python -I`, because editing the script would change its SHA-256 recorded in `results/run_environment.json`;
the commands that were actually run are in `README.md` (`python3 -P`).

TLDR-end: [dark-matter: exp 23] UNRESOLVED (control gate failed): the null gate failed at w96 (28/40, 30/40). Conditional on that, fixed recipes put the tiniest rw models +0.228 and +0.522 nats above their tuned sweep envelope, relative to the largest, TS shows no detectable excess, and the additive step/LR/beta2 penalty does not predict off-optimum tiny runs out of sample; run by Claude Code, Opus 5.5.
