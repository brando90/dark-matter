# Experiment 38 Results: Smallest-Width Leverage Diagnosis and Restricted-Null Wild-Cluster Trade-Off Audit for Profile-LRT Test Inversion (12-30-2026)

**Status:** COMPLETE (`200/200` `DGP-35` replicates + `200/200` `DGP-Porian` pointwise-acceptance/power replicates + `306/306` real-surface full-grid evaluations across `6` surfaces; `3/3` pytest PASS including ledger recomputation and negative-mutation traps; `$0.00` spend)
**Last updated:** 12-30-2026 (Wave 3 post-Light-QA reconciliation: standardized pointwise true-margin acceptance terminology, scoped procedural comparisons non-causally, explicitly flagged early-stopped non-rejections with `p_val: null, p_val_lower_bound: 0.055`, and pinned `FROZEN_PREREG_SHA256`)
**Pre-registration:** [`PREREG.md`](PREREG.md), committed and pushed to `origin/main` at [`78efc4b`](https://github.com/brando90/dark-matter/commit/78efc4b) prior to execution (ICML 2027 Scientific Rigor 12; KKT interior fast-path parity verified to `3.54e-16` against unmodified `run_exp32.py`).
**Saved Artifacts:** [`out/summary.json`](out/summary.json) · [`out/dgp35_reps.jsonl`](out/dgp35_reps.jsonl) · [`out/porian_reps.jsonl`](out/porian_reps.jsonl) · [`out/real_margins_306.jsonl`](out/real_margins_306.jsonl)

## Phase Table

| Phase | Scope | Completed / Target | Status |
|---|---|---:|---|
| 0. Pre-registration | Frozen `PREREG.md` pushed to `origin/main` prior to execution | `1 / 1` (`78efc4b`) | DONE (byte-for-byte SHA-256 verified) |
| 1. `DGP-35` 4-arm comparison | `n_rep = 200` fresh seeds (`202638100..299`) $\times$ `3` margins (`0.05, 0.20, 0.44`) $\times$ `4` arms (`B = 199`) | `200 / 200` | DONE |
| 2. `DGP-Porian` 4-arm + power | `n_rep = 200` fresh seeds (`202638500..699`) $\times$ (`cov 0.05` + `pow 0.10, 0.15`) $\times$ `4` arms (`B = 199`) | `200 / 200` | DONE |
| 3. Real-data 6-surface full grids | `6` empirical surfaces $\times$ `51` margins (`0.00..0.50`, `B = 250`) = `306` cells | `306 / 306` | DONE |
| 4. Deterministic verification | `pytest test_exp38.py` (`FROZEN_PREREG_SHA256`, `WEBB_6`, KKT/early-stop parity, ledger recomputation, negative mutations) | `3 / 3` | PASS |

---

## Bottom Line (`M = 3` Step-Down Holm–Bonferroni Verdicts: `H38-1` CONFIRMED, `H38-3` CONFIRMED, `H38-2` NOT_CONFIRMED)

Experiment 38 evaluates four procedures to diagnose Experiment 36A's profile likelihood-ratio test (LRT) pointwise true-margin acceptance (`86.5%–89.0%` in Exp 36A; `86.5%–90.0%` in fresh `Arm 0` here, where `DGP-Porian` has `67` observations across `16` width clusters) and documents the finite-cluster size–power–monotonicity trade-off across the tested arms:

1. **`H38-1` CONFIRMED ($W = 3{,}712$, $p_{\mathrm{raw}} = 4.16 \times 10^{-19}$, $p_{\mathrm{Holm}} = 1.25 \times 10^{-18}$):**
   - **Matched optimizer budgets (`Arm 1: OptMatch-Unrestricted`):** running `fast=True` symmetrically on both $T_{\mathrm{obs}}$ and $T_b$ yields `84.5%–88.0%` pointwise true-margin acceptance (slightly below `86.5%–90.0%` in `Arm 0: Baseline-Exp32`).
   - **Minimum-width residual shrinkage (`res_free` vs. `res_0`):** across the `220` selected active one-sided replicates (`92` on `DGP-35` $\Delta_0 = 0.20$ + `128` on `DGP-Porian` $\Delta_0 = 0.05$ where $\hat{\Delta} < \Delta_0$), unrestricted 6-parameter fitting produces smaller minimum-width root-mean-square (RMS) residuals than restricted null fitting in **`177 / 220 = 80.5%`** of active draws (median $\mathrm{RMS}(r_{\mathrm{free}, w_{\min}}) / \mathrm{RMS}(r_{0, w_{\min}}) = 0.726$ on `DGP-35` [`0.0028` vs. `0.0038` nats, against true $\sigma_{w_{\min}} = 0.0637$] and `0.753` on `DGP-Porian` [`0.0153` vs. `0.0203` nats, against $\sigma_{w=96} = 0.0260$, noting `DGP-Porian`'s largest empirical noise scale occurs at $w=160$, $\sigma_{w=160} = 0.0356$]). Because `Arm 1 -> Arm 2` changes the residual source across all widths, the degrees-of-freedom factor ($\sqrt{G/(G-1)}$ vs. $\sqrt{G/(G-2)}$), and the bootstrap RNG stream, we report these as observed procedural comparisons rather than an isolated single-width causal share.
2. **`H38-3` CONFIRMED (exact two-sided McNemar $p_{\mathrm{raw}} = 1.21 \times 10^{-4}$, $p_{\mathrm{Holm}} = 1.21 \times 10^{-4}$):**
   - Across `400` independent synthetic surfaces (`200` `DGP-Porian` $\Delta_0 = 0.05$ + `200` `DGP-35` $\Delta_0 = 0.20$), `Arm 3: Restricted-Webb-WC` (restricted $H_0(\Delta_0)$ residuals + Webb 6-point wild-cluster weights) reduces paired false rejections from **`43 / 400 = 10.75%` (`89.25%` pointwise acceptance) to `25 / 400 = 6.25%` (`93.75%` pointwise acceptance)**, with `20` vs. `2` discordances.
   - On `DGP-Porian` ($G = 16$ widths, $\Delta_0 = 0.05$), restricted-null wild-cluster resampling reaches **`191 / 200 = 95.5%`** pointwise acceptance in `Arm 2` (`9/200` rejections, two-sided 95% exact CI `[91.63%, 97.92%]`, $p = 0.673$) and **`192 / 200 = 96.0%`** in `Arm 3` (`8/200` rejections, two-sided 95% exact CI `[92.27%, 98.26%]`, $p = 0.787$) vs. `90.0%` (`Arm 0`) and `88.0%` (`Arm 1`).
3. **`H38-2` NOT_CONFIRMED (Joint Validation Gate Failed) — Locked Reporting Rule Enforced:**
   - Although `Arm 3` passes the $\le 17/200$ (`8.5%`) cell threshold on `3 / 4` cells (`DGP-Porian` $G=16, \Delta_0 = 0.05$: `192/200 = 96.0%`; `DGP-35` $G=8, \Delta_0 = 0.20$: `183/200 = 91.5%`; `DGP-35` $G=8, \Delta_0 = 0.44$: `186/200 = 93.0%`), on `DGP-35` ($G = 8, \Delta_0 = 0.05 < \sigma_{w_{\min}} = 0.0637$) it rejects `20 / 200 = 10.0%` (`180/200 = 90.0%` pointwise acceptance, 4-cell Holm binomial $p = 0.0107 < 0.05$).
   - Under the true single-term null $\Delta_{\mathrm{true}} = 0$ on `DGP-Porian` ($G = 16$), restricted residuals $y - \hat{y}_0(\Delta_0)$ grow with $\Delta_0$, lowering `Arm 3` rejection power to **`144 / 200 = 72.0%`** at $\Delta_0 = 0.15$ (below the `80.0%` gate; `89 / 200 = 44.5%` at $\Delta_0 = 0.10$), and two low-$G$ real grids exhibit single-exceedance (`12/251 -> 13/251`) tail reversals (`striped_hyena_26_rep` at `[0.48, 0.49]` and `exp35_joint_means_c0` at `[0.26, 0.27]`), while the four $G \ge 15$ grids remain monotone (`porian_rw_ts_c0` `0.06`, `porian_owt2_ts_c0` `0.10`, `chinchilla_clean_234_c0` `0.01` [using `43`-cluster reconstructed $N_{\mathrm{nonemb}}$], `openlm_3corpora_c0` `0.21` [using `15` pooled `corpus x width` clusters vs. Exp 36's per-corpus `5`-scale fits]).
   - **Per Section 4 of `PREREG.md` (`78efc4b`):** because `H38-2` failed, **all profile-LRT test-inversion bounds remain descriptive diagnostics** in the manuscript.

---

## Detailed Tables

### Table 1 — Four-Arm Pointwise True-Margin Acceptance (`Delta_true = Delta_0`) and Null Rejection Power (`Delta_true = 0 < Delta_0`, `n_rep = 200`, `B = 199`)

| Benchmark Cell (`n_rep = 200`) | `Arm 0: Baseline-Exp32` (`asym + res_free + Rad`) | `Arm 1: OptMatch-Unres` (`sym + res_free + Rad`) | `Arm 2: Restricted-Rad-WC` (`sym + res_0 + Rad`) | `Arm 3: Restricted-Webb-WC` (`sym + res_0 + Webb6`) |
|---|---:|---:|---:|---:|
| **Pointwise Accept.** `DGP-Porian` ($G=16, \Delta_0=0.05$) | `90.0%` (`20/200` rej, $p=.0027$) | `88.0%` (`24/200` rej) | **`95.5%`** (`9/200` rej, $p=.673$) | **`96.0%`** (`8/200` rej, CI `[92.3%, 98.3%]`) PASS |
| **Pointwise Accept.** `DGP-35` ($G=8, \Delta_0=0.05$) | `86.5%` (`27/200` rej, $p=3\text{e-}6$) | `84.5%` (`31/200` rej) | `90.0%` (`20/200` rej, $p=.0027$) | `90.0%` (`20/200` rej, CI `[85.0%, 93.8%]`) FAIL (`>8.5%`) |
| **Pointwise Accept.** `DGP-35` ($G=8, \Delta_0=0.20$) | `88.5%` (`23/200` rej, $p=.00019$) | `88.0%` (`24/200` rej) | **`92.5%`** (`15/200` rej, $p=.078$) | **`91.5%`** (`17/200` rej, CI `[86.7%, 95.0%]`) PASS |
| **Pointwise Accept.** `DGP-35` ($G=8, \Delta_0=0.44$) | `87.5%` (`25/200` rej, $p=2.6\text{e-}5$) | `87.0%` (`26/200` rej) | **`94.0%`** (`12/200` rej, $p=.300$) | **`93.0%`** (`14/200` rej, CI `[88.5%, 96.1%]`) PASS |
| **Power** `DGP-Porian` ($G=16, \Delta_{\mathrm{true}}=0$ vs. $\Delta_0=0.10$) | `76.0%` (`152/200`, size-inflated) | `75.0%` (`150/200`, size-inflated) | `48.5%` (`97/200`) | `44.5%` (`89/200`, CI `[37.5%, 51.7%]`) |
| **Power** `DGP-Porian` ($G=16, \Delta_{\mathrm{true}}=0$ vs. $\Delta_0=0.15$) | `91.5%` (`183/200`, size-inflated) | `91.0%` (`182/200`, size-inflated) | `74.5%` (`149/200`) | `72.0%` (`144/200`, CI `[65.2%, 78.1%]`, `<80%` gate) |

*(Note on archived simulation ledgers: at `B = 199`, strict `p < 0.05` rejects when bootstrap exceedances are `<= 8` [`9/200 = 0.045 < 0.05`, whereas `9` exceedances give `10/200 = 0.050`]; `PREREG.md`'s prose note saying `10/200` was off by one in the conservative direction, so stopping once exceedances exceed `10` is strictly decision-preserving. Replicate JSONL records stopped early store `p_val: null, p_val_lower_bound: 0.055, early_stopped_nonrej: true`, while all `306` real-surface grid evaluations run all `B = 250` draws without early stopping.)*

### Table 2 — Complete-Grid (`0.00..0.50`, `51` Margins, `B = 250`) Empirical Comparison (`Arm 3: Restricted-Webb-WC` vs. `Exp 32/36`)

| Empirical Surface | $n$ / Clusters $G$ | Prior Unrestricted Bound (nats) | `Exp 38` Restricted-Webb First Rejection / Largest Non-Rejected (nats) | Grid Monotonicity (`Reversals`) | Design & Diagnostic Note |
|---|---:|---:|---:|---|---|
| `porian_rw_ts_c0` | `67 / 16` | `0.05` (`0.06` in Exp 37) | **`0.06` / `0.05`** ($p_{0.05}=0.084, p_{0.10}=0.008$) | Monotone (`0`) | Same 16-width clustering as `DGP-Porian` |
| `porian_owt2_ts_c0` | `67 / 16` | `0.07` | **`0.10` / `0.09`** ($p_{0.05}=0.167, p_{0.10}=0.044$) | Monotone (`0`) | Same 16-width clustering (`0.07 -> 0.10` nats) |
| `chinchilla_clean_234_c0` | `234 / 43` | `0.01` (i.i.d. total $N$ in Exp 32) | **`0.01` / `0.00`** ($p_{0.05}=0.004$) | Monotone (`0`) | Uses `43`-cluster reconstructed $N_{\mathrm{nonemb}}$ design |
| `openlm_3corpora_c0` | `98 / 15` | `0.01` ($G=5$ per-corpus in Exp 36) | **`0.21` / `0.20`** ($p_{0.05}=0.096, p_{0.10}=0.088$) | Monotone (`0`) | Uses pooled `15` `corpus x width` clusters (design differs from Exp 36) |
| `striped_hyena_26_rep` | `26 / 14` | `0.32` | `0.37` first rej / `0.50` max acc | **Non-monotone (`[0.48, 0.49]`, `12->13/251`)** | 1-exceedance boundary crossing at large $\Delta_0$ |
| `exp35_joint_means_c0` | `24 / 8` | `0.44` (`0.40` in Exp 37) | `0.26` first rej / `0.36` max acc (`0.37` bin) | **Non-monotone (`[0.26, 0.27]`, `12->13/251`)** | 1-exceedance boundary crossing at $G=8$ |

**TLDR-end:** [dark-matter: Experiment 38] Pre-registered (`78efc4b`) 4-arm comparison (`400` synthetic surfaces + `306` real-grid cells, `3/3` pytest PASS) shows smaller minimum-width residuals under unrestricted fitting in `177/220 = 80.5%` of active draws (`H38-1` $p_{\mathrm{Holm}}=1.25\times 10^{-18}$) while matched optimizer budgets give `84.5%–88.0%` pointwise acceptance; restricted-Webb wild-cluster resampling cuts paired false rejections (`43/400 = 10.75% -> 25/400 = 6.25%`, `H38-3` McNemar $p_{\mathrm{Holm}}=1.21\times 10^{-4}$) and reaches `192/200 = 96.0%` pointwise acceptance on $G=16$ `DGP-Porian` (`rw` `0.06`, `owt2` `0.10` nats), while `H38-2` fails (`DGP-35` $G=8, \Delta_0=0.05$ at `90.0%` pointwise acceptance; `DGP-Porian` $\Delta_0=0.15$ power `72.0%`; `1`-exceedance low-$G$ tail reversals), keeping inversion bounds descriptive per the locked reporting rule.
