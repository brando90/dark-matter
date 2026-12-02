# Experiment 21 (12-01-2026): width random-effects nested joint-law test, rw and owt2, two schedules, three counts

**Doc link:** <https://github.com/brando90/dark-matter/blob/main/experiments/21_clustered_nested_joint_lrt_rw_owt2_counts_start_01Dec2026/README.md>

**TLDR:** Folder 19's owt2 fast-term detection assumed independent noise across the five token slices of one training run. This folder recalibrates the same nested test with a bootstrap that carries a random effect per width, gates it with 100-replicate controls on 12 design grids (rw and owt2, the tuned-constant slices TS and the independent cosine runs BC, and the tied, E5 and non-embedding counts), and only then runs the real data.

Date: 12-01-2026. As of 12-01-2026. Owner: Claude Code (model Claude Opus 5.5, `claude-opus-5-5`), Python CPU on skampere1. Status and result: see [results.md](results.md).

## Dark-matter question

Why do the tiniest models live off the scaling curve, and what correction brings them back? Here: once within-width correlation is calibrated out, does a fast N term survive on top of the additive Chinchilla joint law, and does counting embeddings as E5 measured (1.66% of a body parameter) remove it?

## Why this runs next

Folder 19 left three gaps: (1) owt2's p = 0.034965 under independent noise became 0.121756 under correlation 0.5 within a width, its sigma_hat was 9.512 times the seed sd, and stress control S1 gave 6 of 20 false detections, because the 5 TS slices at a width are one training trajectory; (2) rw got no verdict because 20 control replicates were too few (15 of 20 against 16, Wilson 0.53 to 0.89); (3) only the tied count and only TS were tested.

## Models (additive, never multiplicative)

n = N_c / 1e6, d = D / 1e9. M1: y = E + A n^-alpha + B d^-beta. M2: M1 + C n^-gamma with gamma >= alpha + 0.15 (gamma is the fast exponent; C n^-gamma matters at small N). All coefficients non-negative. Fitter and statistic: `py_src.nested_joint_lrt.Design` unchanged, T = npts ln(RSS1 / RSS2).

## Estimator: width random-effects bootstrap (`common.py`)

Standardized weighted M1 residuals e_i = sqrt(w_i) (y_i - f1.fitted_i) are grouped by width (W = 16 widths on every grid). One-way random-effects method of moments gives a between-width component tau2_raw = max(0, (MSB - MSW) / n0); the total second moment sum e_i^2 / npts is split into tau2_raw and the rest, and both are rescaled by npts / (npts - 5): tau2_hat + sigma_eps2_hat = RSS1 / (npts - 5), folder 19's sigma_hat^2, and sigma_eps2_hat >= 1e-12. Each draw: u_g ~ N(0, tau2_hat) per width, eps_i ~ N(0, sigma_eps2_hat) per point, y* = f1.fitted + (u_g(i) + eps_i) / sqrt(w_i), T*_b = statistic(y*). p = (1 + #{T* >= T - 1e-12}) / (B + 1); detect iff p <= 0.05. When tau2_hat = 0 this is folder 19's bootstrap bit for bit (unit test).

## Design grids (`build_designs.py`)

Porian et al. loaded only with `py_src.safe_pickle.load_xz_pickle` (SHA-256 checked).

| Schedule | Points per dataset | What a point is |
|---|---|---|
| TS (tuned, short warmup, constant LR) | 65 | one run per width, read at D / N_tied in {5, 10, 20, 40, 80}; exact parity with folder 19's `design_{rw,owt2}.csv` checked |
| BC (base, short warmup, cosine to the run's own length) | 59 | each run's own final loss, kept iff 5 <= D / N_tied <= 80; every point a separate training run |

Counts: `tied` N_nonemb + 50432 w; `e5_c` N_nonemb + 0.016594 x 2 x 50432 w (E5 phase 1 primary M1 c, 0.01659374357146154 in `11_e5_embedding_ladder_runs/out/phase1/analysis.json`); `nonemb` N_nonemb. Weights 1 / sd^2 with folder 19's log-interpolated `seed_sigma.csv` seed sd (the same sd on BC, which was not seed-replicated).

## Controls, fixed before any run (`controls.py`)

Every (dataset, schedule, count) grid, its real (N_c, D, sd); truth y = 2.0 + 3.0 (N_c/1e6)^-0.6 + 1.0 (D/1e9)^-0.2; noise sd_i (sqrt(rho) u_g + sqrt(1 - rho) z_i); B = 200; seeds SeedSequence([20261201, dataset, schedule, count, control, replicate]).

| Control | Truth and noise | Replicates | Rule |
|---|---|---|---|
| G1 `null_indep` | joint law, rho 0 | 100 | detections <= 10 of 100 |
| G2 `null_corr05` | joint law, rho 0.5 | 100 | detections <= 10 of 100 |
| G3 `fast03_corr05` | + 0.30 (N_c / N_c_min)^-1.4, rho 0.5 | 100 | detections >= 80 of 100 |
| MDE `fast02_corr05`, `fast01_corr05` | + 0.20 and + 0.10, rho 0.5 | 50 each | descriptive |
| MDE `null_corr08` | joint law, rho 0.8 | 50 | descriptive |

A grid is gated in iff G1, G2 and G3 all pass on it. `real_data.py` reads `results/controls_summary.json` and refuses every grid that failed any gate.

## Pre-registered question and decision rule

Question: once within-width correlation is calibrated out with 100-replicate gates, does a fast N term survive on rw or owt2 (TS or BC) under N_tied and under N_e5 (B = 1000 width-RE draws per gated real test)?

- **REAL FAST N TERM SURVIVES** iff, on at least one (dataset, schedule), gated width-RE p <= 0.05 at both `tied` and `e5_c`, with the fitted fast term at width 96 >= +0.05 nats (read at both counts).
- **CLEARED BY CORRELATION + E5 COUNT** iff G1 to G3 pass on rw TS e5_c and owt2 TS e5_c, and every gated `e5_c` test gives p > 0.05.
- Otherwise **CONVENTION- OR SCHEDULE-SPECIFIC**; **NO VERDICT** if no `e5_c` grid is gated in.

The `nonemb` count is run and reported; it does not enter the rule. Reported beside it: tied independent-bootstrap p, tied width-RE p and e5_c width-RE p, so the step that changes owt2 is visible.

## Files and rerun

```bash
cd experiments/21_clustered_nested_joint_lrt_rw_owt2_counts_start_01Dec2026
export OPENBLAS_NUM_THREADS=1
python3 -P build_designs.py          # results/design_*.csv, design_parity.json
python3 -P test_clustered.py         # results/test_clustered.txt
python3 -P ../19_token_budget_nested_lrt_controls_first_start_27Nov2026_end_27Nov2026/test_nested_lrt.py
python3 -P controls.py --workers 12 --only gates
python3 -P summarize_controls.py     # results/controls_summary.{json,csv}
python3 -P real_data.py --workers 12 # gated; results/real_results.json
python3 -P controls.py --workers 12 --only mde
python3 -P summarize_controls.py
python3 -P run_environment.py        # results/run_environment.json
python3 -P report_numbers.py > results/report_numbers.txt
python3 -P check_results_md.py
```

`-P` rather than `-I`: on this host numpy, scipy and pandas live in the user site directory, which `-I` hides; `-P` still keeps the script directory and the working directory off the import path.

## Result (added 12-01-2026 after the run; everything above is the text hashed before the controls)

Preregistered rule output (mechanical): **CLEARED BY CORRELATION + E5 COUNT.** Substantive verdict: **unresolved on TS.** A width random effect of 0 does not clear owt2 TS tied (p 0.021978). The owt2 TS e5_c non-detection (p 0.236763) sits at an uncalibrated E = 0, alpha = 0.0556 boundary fit. BC shows no detection under any count (p 1.000000). All 12 grids passed G1 to G3, with 0 to 6, 2 to 9 and 90 to 100 of 100 detections. Every gated e5_c test has p > 0.05: owt2 TS 0.236763, rw TS 0.567433, BC 1.000000 on both datasets. The correlation part did no work on real data: the width random effect is estimated at exactly 0 on every real TS ladder, and owt2 TS tied stays at width-RE p 0.021978 (folder 19's seed reproduces 0.034965 exactly). The E5 count moves owt2 TS from detection at tied to non-detection at e5_c. That is non-detection, not removal, because the TS e5_c joint fit sits at E = 0 with alpha about 0.05, a shape the controls did not simulate, and power at +0.10 nats is 26 of 50. The non-blocking MDE controls ran after `real_data.py`; the blocking gates ran before it. Rerun note (QA 12-01-2026): under `python3 -P`, the scripts import `common` only when the working directory is on the import path. On skampere1, a `PYTHONPATH` ending in `:` provides it. Elsewhere, run `PYTHONPATH=. python3 -P ...` from this folder. The `-P` sentence above is part of the hashed text and is left unchanged. Tables, MDE curve, caveats and QA response: [results.md](results.md).

## Addendum, pre-registered 12-01-2026 before `controls_e0.py` ran: boundary controls at the real fitted E = 0 shape

Gap: the 12 gated controls above simulated a generic truth (E 2.0, A 3.0, alpha 0.6, B 1.0, beta 0.2) with seed-sd noise, while the real e5_c fits on TS land at E = 0 with alpha about 0.05 and the real residual scale is about 9.5 x the seed sd. This addendum reruns the size and power controls with the truth set to each grid's own real fitted M1 law (including the E = 0 fit) and the real fitted noise (`controls_e0.py`, `summarize_e0.py`; model and noise in the docstring). Grids: owt2 TS e5_c and rw TS e5_c. Real width random effect is 0 on TS, so rho = 0.

| Control | Truth, planted fast term | Replicates | Rule |
|---|---|---|---|
| E1 `e0_null` | real M1 law, none | 40 | detections <= 4 of 40 (size, the 10% rate of the first gates) |
| E3 `e0_fast03` | + 0.30 (N_c / N_c_min)^-1.4 | 20 | detections >= 16 of 20 (power, the 80% rate of the first gates) |
| `e0_fast01` | + 0.10 | 20 | descriptive power |

Updated reading of the TS e5_c non-detection (fixed now): both grids pass E1 and E3 -> the non-detection is calibrated at the real E = 0 shape and reads as "no fast term detected at a stated power" (report the +0.10 power); E1 fails on a grid -> its p is not trustworthy and the result stays unresolved; E1 passes but E3 fails -> underpowered, unresolved. The pre-registered rule output above is not recomputed; this addendum only changes how the TS e5_c result is labelled.

Size correction, 12-01-2026, still before the controls ran: a 1-replicate-per-control timing test of the committed script (6 replicates, seeds rep 0, kept as rows 0 of the final design) took about 50 CPU seconds per replicate, 3 times the first gates, because boundary fits are slow. The committed 100/50/50 design would need about 5.6 CPU hours against the 1 to 2 hours budgeted, so replicates are cut to 40/20/20 per grid (about 2.2 CPU hours) with the same rates: E1 detections <= 4 of 40, E3 detections >= 16 of 20. The wider intervals are reported. The timing test showed (not used to choose anything else): null 0 of 1 on both grids, +0.30 detected 1 of 1 on owt2 and 0 of 1 on rw, +0.10 0 of 1 on both.

Result of the addendum (12-01-2026, run after the preregistration above; 160 replicates, 0.64 CPU hours on skampere2; items 109 to 117 of `results/report_numbers.txt`). Size is 1 of 40 on both grids. owt2 TS e5_c passes E1 and E3 (power 18 of 20 at +0.30; 4 of 20 at +0.10), so its non-detection (p 0.236763) reads as no fast term detected at a stated power (18 of 20, Wilson 0.70 to 0.97, at +0.30 nats; 4 of 20, Wilson 0.08 to 0.42, at +0.10; size 1 of 40, Wilson 0.00 to 0.13; rho 0 only). rw TS e5_c fails E3 (2 of 20 at +0.30, Wilson 0.03 to 0.30), so it is underpowered and stays unresolved; the preregistered rule above is written for both grids jointly, and the two grids are reported separately. The real noise scales used were 9.276 (owt2) and 11.108 (rw) times the seed sd (the line above says about 9.5, which is the tied owt2 value, 9.512). The six rep 0 replicates of the timing test were not kept: skampere2 ran all 160 replicates from an empty folder, and rep 0 gave the same detections as the timing test (the slowness was host load, not the boundary fits). The mechanical rule output is unchanged. The replicate cut above was larger than needed (about 14 CPU seconds per replicate on skampere2, not the 50 measured on the loaded skampere1). Details: [results.md](results.md).
