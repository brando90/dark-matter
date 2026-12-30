# Experiment 38 Results: Smallest-Width Leverage Diagnosis and Calibrated Restricted-Null Wild-Cluster Repair of Profile-LRT Test-Inversion Undercoverage (12-30-2026)

**Status:** COMPLETE (`200/200` `DGP-35` replicates + `200/200` `DGP-Porian` coverage/power replicates + `306/306` real-surface full-grid evaluations across `6` surfaces; `3/3` pytest PASS; `$0.00` spend)
**Last updated:** 12-30-2026 14:09 CST
**Pre-registration:** [`PREREG.md`](PREREG.md), committed and pushed to `origin/main` at [`78efc4b`](https://github.com/brando90/dark-matter/commit/78efc4b) prior to execution (ICML 2027 Scientific Rigor 12; KKT interior fast-path parity verified to `3.54e-16` against unmodified `run_exp32.py`).
**Saved Artifacts:** [`out/summary.json`](out/summary.json) · [`out/dgp35_reps.jsonl`](out/dgp35_reps.jsonl) · [`out/porian_reps.jsonl`](out/porian_reps.jsonl) · [`out/real_margins_306.jsonl`](out/real_margins_306.jsonl)

## Phase Table

| Phase | Scope | Completed / Target | Status |
|---|---|---:|---|
| 0. Pre-registration | Frozen `PREREG.md` pushed to `origin/main` prior to execution | `1 / 1` (`78efc4b`) | DONE |
| 1. `DGP-35` 4-arm factorial | `n_rep = 200` fresh seeds (`202638100..299`) $\times$ `3` margins (`0.05, 0.20, 0.44`) $\times$ `4` arms (`B = 199`) | `200 / 200` | DONE |
| 2. `DGP-Porian` 4-arm + power | `n_rep = 200` fresh seeds (`202638500..699`) $\times$ (`cov 0.05` + `pow 0.10, 0.15`) $\times$ `4` arms (`B = 199`) | `200 / 200` | DONE |
| 3. Real-data 6-surface full grids | `6` empirical surfaces $\times$ `51` margins (`0.00..0.50`, `B = 250`) = `306` cells | `306 / 306` | DONE |
| 4. Deterministic verification | `pytest test_exp38.py` (Rigor 12 sections, Webb moments, KKT/early-stop parity, 306-cell audit) | `3 / 3` | PASS |

---

## Bottom Line (`M = 3` Step-Down Holm–Bonferroni Verdicts: `H38-1` CONFIRMED, `H38-3` CONFIRMED, `H38-2` NOT_CONFIRMED)

Experiment 38 isolates the exact mechanism behind Experiment 36A's profile likelihood-ratio test (LRT) inversion undercoverage (`86.5%–90.0%` vs. nominal `95%`) and reveals a structural finite-cluster size–power–monotonicity trade-off:

1. **`H38-1` CONFIRMED ($W = 3{,}712$, $p_{\mathrm{raw}} = 4.16 \times 10^{-19}$, $p_{\mathrm{Holm}} = 1.25 \times 10^{-18}$):**
   - **Optimizer budget asymmetry (`Arm 1: OptMatch-Unrestricted`) explains `0%` of the undercoverage:** matching `fast=True` on both $T_{\mathrm{obs}}$ and $T_b$ slightly *lowers* coverage (`84.5%–88.0%` vs. `86.5%–90.0%` in `Arm 0: Baseline-Exp32`).
   - **Smallest-width high-leverage residual shrinkage (`res_free` vs. `res_0`) drives the undercoverage:** across the `220` active one-sided replicates (`92` on `DGP-35` $\Delta_0 = 0.20$ + `128` on `DGP-Porian` $\Delta_0 = 0.05$ where $\hat{\Delta} < \Delta_0$), fitting the 6th unrestricted fast column $(N/N_{\min})^{-(\alpha+0.67)}$ absorbs smallest-width noise into $\hat{\Delta}$, shrinking smallest-width root-mean-square (RMS) residuals below restricted null residuals in **`177 / 220 = 80.5%`** of active draws (median $\mathrm{RMS}(r_{\mathrm{free}, w_{\min}}) / \mathrm{RMS}(r_{0, w_{\min}}) = 0.726$ on `DGP-35` [`0.0028` vs. `0.0038` nats, against true $\sigma_{w_{\min}} = 0.0637$] and `0.753` on `DGP-Porian` [`0.0153` vs. `0.0203` nats, against true $\sigma_{w_{\min}} = 0.0260$]).
2. **`H38-3` CONFIRMED (exact two-sided McNemar $p_{\mathrm{raw}} = 1.21 \times 10^{-4}$, $p_{\mathrm{Holm}} = 1.21 \times 10^{-4}$):**
   - Across `400` independent synthetic surfaces (`200` `DGP-Porian` $\Delta_0 = 0.05$ + `200` `DGP-35` $\Delta_0 = 0.20$), replacing unrestricted residuals with restricted $H_0(\Delta_0)$ null residuals + Webb 6-point wild-cluster weights (`Arm 3: Restricted-Webb-WC`) reduces false rejections from **`43 / 400 = 10.75%` (`89.25%` coverage) to `25 / 400 = 6.25%` (`93.75%` coverage)**, rescuing `20` false rejections against only `2` new rejections.
   - On `DGP-Porian` ($G = 16$ widths, $\Delta_0 = 0.05$), restricted-null wild-cluster resampling restores **exact nominal coverage: `95.5%` (`Arm 2` Rademacher, `9/200 = 4.5%`, $p = 0.673$) and `96.0%` (`Arm 3` Webb-6, `8/200 = 4.0%`, $p = 0.787$)** vs. `90.0%` (`Arm 0`) and `88.0%` (`Arm 1`).
3. **`H38-2` NOT_CONFIRMED (`3/4` coverage cells pass $\le 8.5\%$, `1` cell at `10.0%`; power `72.0%` vs. `80.0%` bar) — Locked Reporting Rule Enforced:**
   - Although `Arm 3` passes the $\le 8.5\%$ (`>= 91.5%` coverage) gate on `3 / 4` cells (`DGP-Porian` $\Delta_0 = 0.05$: `96.0%`; `DGP-35` $\Delta_0 = 0.20$: `91.5%`; `DGP-35` $\Delta_0 = 0.44$: `93.0%`), at small cluster count $G = 8$ and near-zero boundary $\Delta_0 = 0.05 < \sigma_{w_{\min}} = 0.0637$ (`DGP-35` $\Delta_0 = 0.05$) it rejects `20 / 200 = 10.0%` (`90.0%` coverage, vs. `13.5%` `Arm 0` and `15.5%` `Arm 1`; 4-cell Holm binomial $p = 0.0107 < 0.05$).
   - Simultaneously, under the true single-term null $\Delta_{\mathrm{true}} = 0$, restricted residuals $y - \hat{y}_0(\Delta_0)$ include $H_1$ misspecification bias as $\Delta_0$ grows, lowering `DGP-Porian` rejection power at $\Delta_0 = 0.15$ from `91.5%` (`Arm 0`, size-uncalibrated) to **`72.0%` (`144 / 200`, `Arm 3`; `74.5%`, `Arm 2`)** — below the pre-registered `80.0%` gate — and inducing large-margin reject-to-accept reversals on the two lowest-cluster real surfaces (`striped_hyena_26` at `[0.48, 0.49]` and `exp35_joint_means` at `[0.26, 0.27]`), while all four $G \ge 15$ surfaces remain strictly monotone (`0` reversals: Porian `rw` `0.06` nats, Porian `owt2` `0.10` nats, Cleaned Chinchilla `0.01` nats, OpenLM 3-corpora `0.21` nats).
   - **Per Section 4 of `PREREG.md` (`78efc4b`):** because `H38-2`'s conjunctive universal gate is not met, **all profile-LRT test-inversion bounds remain labeled descriptive diagnostics** in the manuscript, accompanied by both the historical `Exp 32` unrestricted bounds and the `Exp 38` restricted-Webb diagnostics.

---

## Detailed Tables

### Table 1 — Four-Arm Factorial Coverage (`Delta_true = Delta_0`) and Power (`Delta_true = 0 < Delta_0`, `n_rep = 200`, `B = 199`)

| Benchmark Cell (`n_rep = 200`) | `Arm 0: Baseline-Exp32` (`asym + res_free + Rad`) | `Arm 1: OptMatch-Unres` (`sym + res_free + Rad`) | `Arm 2: Restricted-Rad-WC` (`sym + res_0 + Rad`) | `Arm 3: Restricted-Webb-WC` (`sym + res_0 + Webb6`) |
|---|---:|---:|---:|---:|
| **Coverage** `DGP-Porian` ($G=16, \Delta_0=0.05$) | `90.0%` (`20/200` rej, $p=.0027$) | `88.0%` (`24/200` rej) | **`95.5%`** (`9/200` rej, $p=.673$) | **`96.0%`** (`8/200` rej, $p=.787$) PASS |
| **Coverage** `DGP-35` ($G=8, \Delta_0=0.05$) | `86.5%` (`27/200` rej, $p=3\text{e-}6$) | `84.5%` (`31/200` rej) | `90.0%` (`20/200` rej, $p=.0027$) | `90.0%` (`20/200` rej, $p=.0027$) FAIL (`>8.5%`) |
| **Coverage** `DGP-35` ($G=8, \Delta_0=0.20$) | `88.5%` (`23/200` rej, $p=.00019$) | `88.0%` (`24/200` rej) | **`92.5%`** (`15/200` rej, $p=.078$) | **`91.5%`** (`17/200` rej, $p=.024$) PASS (`<=8.5%`) |
| **Coverage** `DGP-35` ($G=8, \Delta_0=0.44$) | `87.5%` (`25/200` rej, $p=2.6\text{e-}5$) | `87.0%` (`26/200` rej) | **`94.0%`** (`12/200` rej, $p=.300$) | **`93.0%`** (`14/200` rej, $p=.130$) PASS |
| **Power** `DGP-Porian` ($\Delta_{\mathrm{true}}=0$ vs. $\Delta_0=0.10$) | `76.0%` (`152/200`, size-inflated) | `75.0%` (`150/200`) | `48.5%` (`97/200`) | `44.5%` (`89/200`) |
| **Power** `DGP-Porian` ($\Delta_{\mathrm{true}}=0$ vs. $\Delta_0=0.15$) | `91.5%` (`183/200`, size-inflated) | `91.0%` (`182/200`) | `74.5%` (`149/200`) | `72.0%` (`144/200`, `<80%` bar) |

### Table 2 — Complete-Grid (`0.00..0.50`, `51` Margins, `B = 250`) Empirical Comparison (`Arm 3: Restricted-Webb-WC` vs. `Exp 32/36`)

| Empirical Surface | $n$ / Clusters $G$ | `Exp 32/36` Unrestricted Bound (nats) | `Exp 38` Restricted-Webb First Rejection / Largest Non-Rejected (nats) | Grid Monotonicity (`Reversals`) | Diagnostic Reading |
|---|---:|---:|---:|---|---|
| `porian_rw_ts_c0` | `67 / 16` | `0.05` (`0.06` in Exp 37) | **`0.06` / `0.05`** ($p_{0.05}=0.084, p_{0.10}=0.008$) | Monotone (`0`) | Tight (`0.06` nats) under `96.0%`-validated $G=16$ `DGP-Porian` |
| `porian_owt2_ts_c0` | `67 / 16` | `0.07` | **`0.10` / `0.09`** ($p_{0.05}=0.167, p_{0.10}=0.044$) | Monotone (`0`) | Modestly wider (`0.07 -> 0.10` nats) once $w_{\min}$ leverage is unshrunk |
| `chinchilla_clean_234_c0` | `234 / 43` | `0.01` | **`0.01` / `0.00`** ($p_{0.05}=0.004$) | Monotone (`0`) | Unchanged (`0.01` nats) at large cluster count $G=43$ |
| `openlm_3corpora_c0` | `98 / 15` | `0.01` ($G=5$ per-corpus) | **`0.21` / `0.20`** ($p_{0.05}=0.096, p_{0.10}=0.088$) | Monotone (`0`) | Pooling `15` corpus$\times$width clusters widens restricted bound to `0.21` |
| `striped_hyena_26_rep` | `26 / 14` | `0.32` | `0.37` first rej / `0.50` max acc | **Non-monotone (`[0.48, 0.49]`)** | Restricted residual inflation under large $\Delta_0$ reverses tail rejection |
| `exp35_joint_means_c0` | `24 / 8` | `0.44` (`0.40` in Exp 37) | `0.26` first rej / `0.36` max acc (`0.37` bin) | **Non-monotone (`[0.26, 0.27]`)** | Small-$G=8$ restricted residual inflation breaks grid monotonicity |

**TLDR-end:** [dark-matter: Experiment 38] Pre-registered (`78efc4b`) 4-arm factorial (`400` synthetic surfaces + `306` real-grid cells, `3/3` pytest PASS) proves profile-LRT undercoverage stems from smallest-width unrestricted leverage shrinkage (`H38-1` $p_{\mathrm{Holm}}=1.25\times 10^{-18}$) rather than optimizer asymmetry; restricted-Webb wild-cluster resampling cuts paired false rejections (`10.75% -> 6.25%`, `H38-3` McNemar $p_{\mathrm{Holm}}=1.21\times 10^{-4}$) and restores `96.0%` coverage on $G=16$ `DGP-Porian` (`rw` `0.06`, `owt2` `0.10` nats), while `H38-2` fails globally (`DGP-35` $G=8, \Delta_0=0.05$ at `90.0%` coverage; `72.0%` power at $\Delta_0=0.15$; small-$G$ large-margin non-monotonicity), keeping inversion bounds descriptive per the locked reporting rule.
