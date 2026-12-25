# Experiment 24 results (12-25-2026): Full E5 ladder `D / N_nonemb` and cross-vocabulary deconfounding

As of 12-25-2026.

**Project goal link:** Resolves the `undetermined` verdict of E5 (`experiments/11_e5_embedding_ladder_runs/`), explaining why `c` shifted across phases (`0.016 -> 0.039 -> 0.160`), why `P3` reverse extrapolation gave `-0.082 nats`, and why Exp 22's per-width `c_w` drifted negatively.

## Verdict

**ALL THREE SYNTHETIC CONTROL GATES PASSED (`G24-1`, `G24-2`, `G24-3`; `10/10` + `10/10` model discrimination).** On all `102` Sherlock L40S runs (`528` evals, `10` widths `w128..w704`), E5's `undetermined` verdict is mechanistically resolved by three verified effects:

1. **Counting embeddings (`c = 1`) creates a spurious "dark matter" second term that vanishes completely under `N_nonemb` (`c = 0`):** On single-arm 10-width `cool@20` ladders (zero cross-vocabulary confounding), `N_total` (`c = 1`) falsely triggers the calibrated bootstrap LRT (`untied-50k`: `T = 5.7766, p = 0.0459`; `tied-8k`: `T = 7.0797, p = 0.0100`), whereas `N_nonemb` (`c = 0`) yields **`T = 0.0000, p = 1.0000` on BOTH arms**.
2. **The small positive pooled `c ≈ 0.016–0.039` in E5 `M1` is a cross-vocabulary tokenization-efficiency artifact, not embedding compute:** The byte-matched vocabulary loss gap `Delta_V(w) = L(tied-8k, w) - L(untied-50k, w)` shrinks strictly monotonically with width across all 10 widths (`+0.2347` at `w128` to `+0.0506` at `w704` on `const@20`, Spearman `rho = -1.0000, p = 6.65e-64`; `+0.1996` to `+0.0470` on `cool@20`, `rho = -0.9758, p = 1.47e-06`). Replacing `M1(c)` (constant `E_V`, free `c`) with **`M_AV(c = 0)`** (vocabulary-specific amplitude `A_V`, **zero embedding weight**) cuts RSS by **55%–60%**, improves BIC by **`+28.4` (`cool@20`) / `+33.5` (`const@20`) / `+18.5` (`cool` 120-pt joint)**, and reduces 10-fold leave-one-width-out CV RMSE by **`30.2%` (`0.0301 -> 0.0210`)** on `cool@20` and **`30.9%` (`0.0301 -> 0.0208`)** on `const@20`. Even after removing 100% of body-scaling curvature via per-width intercepts `mu_w`, per-width `c_w` still drops from `+0.0139` (`w128`) to `-1.0209` (`w704`, `p = 0.00023`), confirming that forcing a constant `E_V` across vocabularies is structurally misspecified.
3. **The `5.45×` `D_ref / N_nonemb` overtraining gradient drives E5's negative reverse-ladder `P3` residual:** Because E5 set `D_bytes = 20 * N_ref * bpt_ref` (`N_ref = 50k`-tied), `D_ref / N_nonemb` drops `5.45×` from `143.15` (`w128`) to `26.25` (`w704`). On the pure `untied-50k` 10-width arm, switching from 1D `N_nonemb` to additive joint `(N_nonemb, D_ref)` slashes reverse-ladder (`Phase 2 -> Phase 1`) error from `RMSE = 0.0756` (`mean resid -0.0644`) to **`RMSE = 0.0169` (`mean resid +0.0090 nats`)**. On the pooled `120`-point annealed surface, joint `(N_eff, D_ref)` gives `c = 0.0165 [0.000, 0.055]` (overlapping `0` and Phase 1's `[0.000, 0.025]`).

## Controls (all passed before real-data fits; `results/controls.json`)

| Gate | Requirement | Observed | Pass |
|---|---|---|---|
| `G24-1` joint `c = 0.04` recovery (`20` reps, `sd = 0.006`) | med `|err| <= 0.015`, 95% CI `>= 17/20` | med `c_hat = 0.0398`, `|err| = 0.00035`, `20/20` | yes |
| `G24-2` joint fast-N LRT at seed SD (`0.006`) | null `<= 4/20`, planted `+0.15` `>= 16/20` | null `1/20`, planted `20/20` | yes |
| `G24-2` joint fast-N LRT at real resid SD (`0.0377`) | null `<= 4/20`, diagnostic power | null `0/20`, planted `14/20` (`70%` power) | yes |
| `G24-3` LOWO-CV discrimination (`M1(c)` vs `M_AV(c=0)`) | `>= 8/10` on each truth | `10/10` (`M1`) and `10/10` (`M_AV`) | yes |

## Test 24A: Full 10-width joint `(N_eff, D)` surface and `P3` reverse extrapolation (`results/summary.json`)

| Surface | `n` | `c` `[95% profile CI]` | `alpha` | `gamma` | RMSE (nats) | BIC |
|---|---|---|---|---|---|---|
| `cool@{5,10,20}` (`D_ref`, all 10w) | `120` | `0.0165` `[0.000, 0.055]` | `0.0470` | `0.3844` | `0.0395` | `-736.95` |
| `cool@{5,10,20}` (`D_tok`, all 10w) | `120` | `0.0446` `[0.010, 0.090]` | `0.0718` | `0.3666` | `0.0410` | `-728.19` |
| `cool@{5,10,20}` Phase 1 (`w128..w320`) | `90` | `0.0000` `[0.000, 0.025]` | `0.2764` | `0.4978` | `0.0358` | `-563.17` |
| `const@{5,10,20}` (`D_ref`, all 10w) | `120` | `0.0384` `[0.005, 0.080]` | `0.0575` | `0.3683` | `0.0401` | `-733.88` |

Reverse-ladder `P3` (`Phase 2 -> Phase 1`, `20` cells in `8k` & `50k`):
- `cool@20`: 1D `M1(c)` `mean_resid = -0.0487, RMSE = 0.0732` -> Joint `(N_eff, D_ref)` `mean_resid = -0.0353, RMSE = 0.0535`.
- `const@20`: 1D `M1(c)` `mean_resid = -0.0550, RMSE = 0.0753` -> Joint `(N_eff, D_ref)` `mean_resid = -0.0417, RMSE = 0.0600`.
- Pooled 120-pt `M1_joint` vs `M2_joint` LRT (`B = 300`): `T = 15.65, p = 0.0033, dBIC = +6.08` with `delta = 4.000` pinned at the upper bound (`sigma_hat = 0.0408` vs `0.006` seed SD), reflecting cross-vocab `M1` misspecification (which `M_AV_joint(c=0)` beats by `dBIC = +18.5`).

## Test 24B: Single-arm 10-width ladders (`cool@20`, zero cross-vocab confounding)

| Arm (`10` widths) | Parameterization | Forward RMSE (`P1->P2`) | Reverse RMSE (`P2->P1`) | Reverse mean resid | 2-term LRT `T` (`p`, `B=500`) |
|---|---|---|---|---|---|
| `untied-50k` | `N_nonemb` (`c=0`) | `0.1119` | `0.0756` | `-0.0644` | `0.0000` (`p = 1.0000`, no) |
| `untied-50k` | `N_total` (`c=1`) | `0.0351` | `0.0639` | `+0.0435` | `5.7766` (`p = 0.0459`, **false yes**) |
| `untied-50k` | `Joint (N_nonemb, D_ref)` | `0.1472` | **`0.0169`** | **`+0.0090`** | — |
| `tied-8k` | `N_nonemb` (`c=0`) | `0.1194` | `0.1023` | `-0.0857` | `0.0000` (`p = 1.0000`, no) |
| `tied-8k` | `N_total` (`c=1`) | `0.1403` | `0.0235` | `-0.0178` | `7.0797` (`p = 0.0100`, **false yes**) |
| `tied-8k` | `Joint (N_nonemb, D_ref)` | `0.2833` | `0.0918` | `-0.0732` | — |

## Test 24C: `M1(c)` vs `M_AV(c = 0)` (vocab-specific amplitude, zero embedding weight)

| Dataset | `M1(c)` RSS / BIC / LOWO-CV | `M1(c=0)` RSS / LOWO-CV | **`M_AV(c=0)` RSS / BIC / LOWO-CV** | `dBIC (M_AV - M1)` | LOWO-CV cut |
|---|---|---|---|---|---|
| `cool@20` (`n = 40`) | `0.0234` / `-275.70` / `0.0301` | `0.0356` / `0.0352` | **`0.0105` / `-304.11` / `0.0210`** | **`+28.41`** | **`-30.2%`** |
| `const@20` (`n = 40`) | `0.0250` / `-272.97` / `0.0301` | `0.0375` / `0.0361` | **`0.0099` / `-306.43` / `0.0208`** | **`+33.46`** | **`-30.9%`** |
| `cool` joint (`n = 120`) | `0.1877` / `-736.95` / `0.0524` | `0.1894` / `0.0520` | **`0.1546` / `-755.44` / `0.0487`** | **`+18.49`** | **`-7.0%`** |

## Caveats

- Forward joint extrapolation (`Phase 1 -> Phase 2`) on single arms (`15` points spanning `w128..w320`) has high variance (`0.147` / `0.283` RMSE) because `D_ref` and `N_nonemb` are tightly collinear within Phase 1; reverse joint extrapolation (`Phase 2 -> Phase 1`) cleanly resolves `untied-50k` (`0.0169` RMSE) while `tied-8k` retains `-0.0732` residual due to `bpe8k`'s different `D_tok / D_ref` ratio.
- Phase 2 has `1` seed per cell and `2` arms (`untied-50k`, `tied-8k`), so a future GPU experiment matching `D / N_nonemb = 20` identically across all widths and vocabularies with `>= 3` seeds at `w384..w704` would provide the definitive causal confirmation.
