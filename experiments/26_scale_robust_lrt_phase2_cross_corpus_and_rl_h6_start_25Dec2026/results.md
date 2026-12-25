# Experiment 26 results (12-25-2026): Scale-robust LRT calibration, Phase-2 wild-cluster cross-corpus sensitivity, and Hypothesis 6 (RL scaling)

As of 12-25-2026.

**Project goal link:** Closes the three remaining methodological gaps across `dark-matter`: (26A) multiplicative-noise LRT over-rejection from Exp 17, (26B) Phase-2 `c` sensitivity + whole-width trajectory correlation + `E >= 1.0` physical-floor sensitivity on Porian and clean Chinchilla, and (26C) Hypothesis 6 (RL scaling) / Stage 1 of `anarres-organization/anarres#122` on 32 Qwen3 Base math RL trajectories.

## Verdict

- **Part 26A (Scale-robust LRT benchmark, `1,280` synthetic ladders): NO SINGLE CALIBRATOR INSIDE `[0.025, 0.075]` ON BOTH NOISE MODELS (GATE `G26-A` NOT MET -> `py_src/two_term_lrt.py` LEFT UNCHANGED).** `additive` rejects `22/600` (`0.0367`) additive vs `87/600` (`0.1450`, worst cell `0.215`) multiplicative; `log_param` achieves strict Type-I control everywhere (`35/600 = 0.0583` multiplicative, worst cell `0.075`; conservative `7/600 = 0.0117` additive; `40/40` strong, `24/40` weak); `wild_normal` cuts multiplicative over-rejection nearly in half (`49/600 = 0.0817`, worst cell `0.120`) while keeping nominal additive size (`21/600 = 0.0350`) and `40/40` strong / `32/40` weak power.
- **Part 26B (Whole-width wild-cluster LRT on Porian & clean Chinchilla): GATE `G26-B` PASSED (`2/20` null, `20/20` planted under AR(1) `rho = 0.8`); ZERO SECOND-TERM DETECTION AT `c = 0` (`N_nonemb`) ACROSS ALL THREE CORPORA.** Under `E >= 1.0` (and `E >= 0.0`), Porian `owt2` TS (`p = 0.230` / `0.085`), Porian `rw` TS (`p = 0.400` / `0.095`), and clean Chinchilla (`n = 234`, `T = 8.66e-7, p = 0.945`) detect no second term at `c = 0`, whereas increasing `c` from `0` to `1` monotonically manufactures `T_obs` up to `29.92` (`owt2`) and `31.11` (`rw`, `p = 0.005`).
- **Part 26C (Hypothesis 6 RL scaling / Anarres `#122` Stage 1): STAGE 2 RFC MERGE GATE `FALSE`.** Trained on `1.7B, 4B, 8B` (`72` points) and evaluated on strictly held-out `14B` (`24` points), 1-term and 2-term (`B_fast = 0.0`) additive `(N, step)` power laws incur `9.52` pp RMSE (`80.6%` pairwise rank accuracy, `0.43` pp allocation regret) versus Anarres's `(rho, H)` starting-policy predictor (`2.29` pp RMSE, `77.8%` pairwise, `0.29` pp regret) and the warm-start constant-gain baseline (`2.15` pp RMSE, `1.00` pp regret).

## Part 26A: Bootstrap LRT calibration (`600` additive + `600` multiplicative null ladders, `B = 199`)

| Mode | Additive null (`n=600`) | Multiplicative null (`n=600`) | Worst cell | Strong (`n=40`) | Weak (`n=40`) | Gate `G26-A` |
|---|---|---|---|---|---|---|
| `additive` | `22/600` (`0.0367`) | `87/600` (`0.1450`) | `0.215` | `40/40` (`1.00`) | `33/40` (`0.825`) | no |
| `log_param` | `7/600` (`0.0117`) | `35/600` (`0.0583`) | `0.075` | `40/40` (`1.00`) | `24/40` (`0.600`) | no (conservative on add.) |
| `wild_normal` | `21/600` (`0.0350`) | `49/600` (`0.0817`) | `0.120` | `40/40` (`1.00`) | `32/40` (`0.800`) | no (`0.0817 > 0.075`) |

## Part 26B: Whole-width wild-cluster nested LRT (`G26-B`: `2/20` null, `20/20` planted at AR(1) `rho = 0.8`)

| Corpus | Floor | `c = 0.0000` | `c = 0.0166` | `c = 0.0387` | `c = 0.0607` | `c = 1.0000` |
|---|---|---|---|---|---|---|
| Porian `owt2` TS | `E >= 0.0` | `T=3.95 (p=0.085)` | `T=11.77 (p=0.025)` | `T=19.83 (p=0.005)` | `T=25.63 (p=0.005)` | `T=29.92 (p=0.005)` |
| Porian `owt2` TS | `E >= 1.0` | `T=0.30 (p=0.230)` | `T=6.24 (p=0.075)` | `T=14.96 (p=0.020)` | `T=21.26 (p=0.005)` | `T=29.92 (p=0.005)` |
| Porian `rw` TS | `E >= 0.0` | `T=3.72 (p=0.095)` | `T=11.71 (p=0.025)` | `T=20.56 (p=0.005)` | `T=27.07 (p=0.005)` | `T=31.11 (p=0.005)` |
| Porian `rw` TS | `E >= 1.0` | `T=0.12 (p=0.400)` | `T=6.96 (p=0.035)` | `T=16.34 (p=0.015)` | `T=23.32 (p=0.005)` | `T=31.11 (p=0.005)` |
| Chinchilla (`n=234`) | `E >= 1.0` | `T=8.66e-7 (p=0.945)` (`E=1.807, alpha=0.345, gamma=0.359, RMSE=0.0141`) | — | — | — | — |

## Part 26C: Hypothesis 6 RL scaling on Qwen3 Base (`1.7B, 4B, 8B -> 14B`, read-only Anarres data)

| Predictor | Held-out `14B` RMSE (pp) | Step-128 RMSE (pp) | Pairwise rank acc. | Mean alloc. regret (pp) |
|---|---|---|---|---|
| `RL-1` (1-term `(N, step)` power law) | `9.52` | `9.12` | `80.6%` (`29/36`) | `0.43` |
| `RL-2` (2-term `(N, step)`, `B_fast = 0.0`) | `9.52` | `9.12` | `80.6%` (`29/36`) | `0.43` |
| Warm-start constant-gain (`pi0(14B) = 0.577`) | `2.15` | `2.14` | `75.0%` (`27/36`) | `1.00` |
| Anarres frozen `(rho, H)` (prospective) | `2.29` | — | `77.8%` | `0.29` |

## Caveats

- In Part 26A, `log_param` provides strictly conservative Type-I error control (`<= 0.075` worst-cell across all 6 additive and multiplicative cells) at the cost of lower weak-signal power (`24/40` vs `33/40`); `py_src/two_term_lrt.py` is kept unchanged per Gate `G26-A`.
- In Part 26C, only `3` training scales (`1.7B, 4B, 8B`) exist in the Qwen3 Base ladder, so a 5-parameter 2-term `N` law is under-identified without pooling; testing higher-order RL scaling requires `>= 6` model scales across multiple families.
