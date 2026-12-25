# Experiment 25 results (12-25-2026): Calibrated Porian sweep envelope and convex quadratic hyperparameter-mistuning law

As of 12-25-2026.

**Project goal link:** Resolves Experiment 23's failed null gate (`G1`) and broken monotone step-floor model (`M_hparam`, `4.830` tiny-end RMSE) on the `566`-run Porian `rw` sweep, testing whether fixed-recipe tiny-model excess is real under a calibrated envelope and whether a convex quadratic log-hyperparameter mistuning law recovers off-optimum tiny models out of sample.

## Verdict

- **All three synthetic control gates PASSED (`G25-1`, `G25-2`, `G25-3`):** Variance-preserving James-Stein empirical-Bayes calibrated `top-6` envelope (`sqrt(lam)`, coupled noise draws, pivotal bootstrap CI) cuts Exp 23's `-0.048 nat` `w96` bias to `-0.0106 nats` (`4.5×` reduction, inside `±0.015`), with null coverage `38/40` and `37/40` (`>= 34/40`).
- **Test 25A (Calibrated direct excess): CONFIRMED.** Fixed-recipe mis-tuning adds `+0.2324 [+0.1720, +0.2971] nats` (`fixed_b64_lr3e3_b95`) and `+0.5259 [+0.4626, +0.5901] nats` (`fixed_b128_lr3e3_b99`) to tiny widths (`w96, w128`) relative to large widths (`w640, w832`), replicating cleanly in the low-noise `w128, w224` stratum (`+0.0861` and `+0.2931 nats`).
- **Test 25B (Convex quadratic hyperparameter law `M_quad_full`): PARTIAL (`H25B-2` SUPPORTED on `N_e5_p2`; `H25B-1` `>= 30%` cut NOT MET on L2 loss).** Replacing Exp 23's monotone step penalty with a PSD convex quadratic penalty in $(\log \mathrm{lr} - \log \mathrm{lr}^*(N), \log \mathrm{bs} - \log \mathrm{bs}^*(N))$ eliminates the `4.830` out-of-sample blow-up, cuts held-out RMSE on `N_e5_p2` (`c = 0.03867`) by `16.3%` (tiny end `0.1935 -> 0.1619`), `19.2%` (large end `0.1399 -> 0.1130`), and `21.2%` (7-fold LOWO-CV `0.1801 -> 0.1419`), and removes **`97.1%`** (`+0.1041 -> +0.0031 nats`) and **`66.1%`** (`+0.3278 -> +0.1112 nats`) of held-out fixed-recipe tiny-model excess out of sample.

## Controls (all passed before real-data fits; `results/controls.json`)

| Gate | Requirement | Observed | Pass |
|---|---|---|---|
| `G25-1` null coverage (`fixed_b64_lr3e3_b95`, all 7w / low-noise) | `>= 34/40` | `38/40` / `35/40` | yes |
| `G25-1` null coverage (`fixed_b128_lr3e3_b99`, all 7w / low-noise) | `>= 34/40` | `37/40` / `39/40` | yes |
| `G25-1` median envelope bias (`w96` / `w128`) | within `±0.015 nats` | `-0.0106` / `-0.0045` | yes |
| `G25-2` planted detection (`fixed_b64` / `fixed_b128`) | `>= 32/40` | `40/40` / `40/40` | yes |
| `G25-3` `M_quad_full` `>= 30%` held-out cut (tiny / large) | `>= 18/20` both, never worse | `20/20` / `20/20` (never worse) | yes |

## Test 25A: Calibrated James-Stein `top-6` excess (`results/summary.json`, `B = 2000`)

| Variant | Stratum | `Delta_small` (nats) | 95% bootstrap CI | `gap_small` | `gap_large` |
|---|---|---|---|---|---|
| `fixed_b64_lr3e3_b95` | `all_w96_w128` | `+0.2324` | `[+0.1720, +0.2971]` | `+0.3057` | `+0.0732` |
| `fixed_b64_lr3e3_b95` | `low_noise_w128_w224` | `+0.0861` | `[+0.0718, +0.0998]` | `+0.1593` | `+0.0732` |
| `fixed_b128_lr3e3_b99` | `all_w96_w128` | `+0.5259` | `[+0.4626, +0.5901]` | `+0.5294` | `+0.0035` |
| `fixed_b128_lr3e3_b99` | `low_noise_w128_w224` | `+0.2931` | `[+0.2789, +0.3066]` | `+0.2966` | `+0.0035` |

## Test 25B: Out-of-sample RMSE (`M_base` vs `M_quad_full` / `M_quad_diag` / `M_quad_huber`)

| Count | Split (train / test) | `M_base` | `M_quad_diag` | `M_quad_full` | `M_quad_huber` | Full cut |
|---|---|---|---|---|---|---|
| `N_e5_p2` | tiny (`438 / 128`) | `0.1935` | `0.1647` | `0.1619` | `0.1701` | `+16.3%` |
| `N_e5_p2` | large (`359 / 207`) | `0.1399` | `0.1155` | `0.1130` | `0.1278` | `+19.2%` |
| `N_e5_p2` | 7-fold LOWO-CV (`566`) | `0.1801` | — | `0.1419` | — | `+21.2%` |
| `N_nonemb` | tiny (`438 / 128`) | `0.2096` | `0.2526` | `0.2487` | `0.1312` | `-18.7%` (Huber `+37.4%`) |
| `N_nonemb` | large (`359 / 207`) | `0.1386` | `0.1382` | `0.1314` | `0.1244` | `+5.2%` (Huber `+10.3%`) |
| `N_nonemb` | 7-fold LOWO-CV (`566`) | `0.1786` | — | `0.1510` | — | `+15.5%` |
| `N_tied` | tiny (`438 / 128`) | `0.2051` | `0.1575` | `0.1570` | `0.2181` | `+23.4%` |
| `N_tied` | large (`359 / 207`) | `0.1509` | `0.1501` | `0.1445` | `0.1804` | `+4.2%` |
| `N_tied` | 7-fold LOWO-CV (`566`) | `0.1866` | — | `0.1503` | — | `+19.5%` |

## Fixed-recipe out-of-sample excess removal (`w96, w128`, trained on `w224..w832`)

| Count | Variant | Raw excess (nats) | Predicted `Q_hat` | Corrected excess | Fraction removed |
|---|---|---|---|---|---|
| `N_e5_p2` | `fixed_b64_lr3e3_b95` | `+0.1041` | `+0.1010` | `+0.0031` | `97.1%` |
| `N_e5_p2` | `fixed_b128_lr3e3_b99` | `+0.3278` | `+0.2166` | `+0.1112` | `66.1%` |
| `N_tied` | `fixed_b64_lr3e3_b95` | `+0.1535` | `+0.0743` | `+0.0792` | `48.4%` |
| `N_tied` | `fixed_b128_lr3e3_b99` | `+0.3772` | `+0.1747` | `+0.2025` | `46.3%` |

## Caveats

- The `566`-run Porian sweep spans extreme off-grid `(lr, bs)` combinations where loss curves are asymmetric (steep divergence walls at high `lr`, flatter plateaus at low `lr`), which limits a symmetric quadratic penalty's overall RMSE cut on the full sweep to `16%–21%` (below the preregistered `30%` bar on L2 loss), even though it removes `66%–97%` of the fixed-recipe tiny-model excess under `N_e5_p2`.
- Under `N_nonemb` (`c = 0`), L2 `M_quad_full` overfits large-width outliers and degrades tiny-end RMSE (`-18.7%`), whereas Huber-loss `M_quad_huber` cuts tiny-end RMSE by `37.4%`.
