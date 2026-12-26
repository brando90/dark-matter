# Project State & Brutally Honest ICML 2027 / Award-Paper Assessment (Round 3 — Final)

- **Date:** 2026-12-26 (updated after Round 3: Experiment 30 [equivalence 95% UCLs & exact `c` CIs], Experiment 31 [12 new GPU runs on `mercury2` GPU 9: same-GPU randomized dual-$D$ + 4-expert top-2 Sparse MoE FFN swap], official `icml2026.sty` upgrade, and Round-3 Dual-Family QA via `agy` CLI + opposite-family `claude` CLI)
- **Repository:** `brando90/dark-matter` (`main`)
- **Manuscript:** `latex/icml2027_dark_matter/00_main_icml2027.pdf` (official `icml2026.sty` + `icml2026.bst`, `9` pages total, main body ends strictly on page `7 <= 8` ICML limit, `0` Overfull boxes, `0` LaTeX errors, `54/54` `verify_paper_numbers.py`, `0` anonymity leaks)
- **Mega Tech Report:** `latex/mega_tech_report.pdf` (covering Experiments 01–31)
- **QA Records:** `experiments/qa_agy_12-25-2026/` (Round 1), `experiments/qa_round2_12-25-2026/` (Round 2), and `experiments/qa_round3_12-25-2026/` (Round 3: `claude_icml_r3_rescore.md`, `agy_exp30_31_qa.md`)

---

## 1. What Round 3 Accomplished (Verified & Committed to `main`)

1. **Experiment 30 (`experiments/30_equivalence_bounds_tost_and_c_ci_start_25Dec2026/`):**
   - Control gate `G30-1` passed `40/40` null coverage, `40/40` planted `+0.08` nat coverage, and `40/40` planted rejection of a `0.05` nat margin at `SD=0.015` under the identifiable fast-exponent band ($\alpha \ge \max(0.05, 0.7\hat{\alpha}_1), \delta \in [0.40, 2.0]$, preventing $A=0$ slow-slope label-switching).
   - **One-sided 95% UCLs ($\mathrm{UCL}_{95}$, $B=400$) at $c=0$:** `0.0328` nats on Porian `rw` TS, `0.0459` nats on Porian `owt2` TS (`0.0746` unconstrained), and `0.0343` nats on each 10-width E5 arm (with wider bounds disclosed on cleaned Chinchilla `0.2061` nats and noisy 5-width Exp 29 `0.3873 / 0.4325` nats).
   - **Bootstrap 95% CIs on $c$ ($B=200$, $0.005$ grid):** Allowing per-vocab $A_V$ collapses the 95% CI on $c$ from $M_1(c)$ `[0.025, 0.060]` (excludes 0) to $M_{A_V}(c)$ `[0.000, 0.020]` on E5 `cool@20` (`33.5%` exact zero) and `const@20` (`30.0%` exact zero), and `[0.000, 0.025]` / `[0.000, 0.035]` on Exp 29.
2. **Experiment 31 (`experiments/31_same_hardware_dual_d_and_sparse_moe_gpu_start_25Dec2026/`):**
   - `12/12` single-seed pseudorandomized runs completed with `rc=0` on a single NVIDIA RTX A4000 (`mercury2` GPU 9; total controlled GPU runs now `154`).
   - **Part 31A (Same-GPU dual-$D$, 6 runs):** Eliminates the L40S-vs-A4000 hardware confound; $L(60 N_0) - L(20 N_0) < 0$ on `3/3` pairs (`-0.7671, -0.8400, -0.9346` nats), with Theorem 3 out-of-sample MAE `0.2381` vs `0.8472` nats against a zero-shift baseline (`3.56×` reduction; honestly discloses 16%–43% under-prediction and reversed `w128 -> w160` trend on `bpe8k` due to short-step optimization gains co-varying with `3×` more steps).
   - **Part 31B (4-expert top-2 Sparse MoE FFN swap, 6 runs, `1.05M–4.31M` active):** Doubling embeddings via untying (`+6.5M` to `+11.3M`) changes loss by `+0.0036` nats mean (within single-seed noise), while `c=1` inflates pooled `tied+untied` RMSE **`6.34×`–`6.68×`** (free-$E$), **`5.62×`–`5.83×`** under non-0-DOF fixed-$E=1.8$ (`0.0669 -> 0.3762` active; `0.0586 -> 0.3418` total), and **`17.11×` / `16.20×`** under strictly out-of-sample cross-tie prediction (`0.0675 -> 1.1544` active; `0.0592 -> 0.9590` total; added after `agy` QA caught 0-DOF bias on 3 widths).
3. **Official `icml2026.sty` + Round-3 QA Overclaim Scrubbing:**
   - Upgraded manuscript to official `icml2026.sty` + `icml2026.bst` (double-blind submission mode, automatic ICML line numbers & margins, `hyperref` loaded after `icml2026`, `<= 8` pages main body, `0` Overfull/errors/leaks).
   - Applied every verified prose/framing fix from opposite-family `claude` Round-3 AC review: clarified Porian `rw` sweep (§5) vs `rw` TS (§6) subsets, reframed §6 as conditional one-sided $\mathrm{UCL}_{95}$ bounds (not "TOST"), explicitly disclosed E5's overtraining cancellation caveat and Exp 29's wide `0.39–0.43` nat bounds, fixed Fig. 1b caption ("paired token-budget comparison", `4/4` arms per schedule), stated `D` units (`10^9` tokens), fixed `29 -> 31` analyses in Intro, reframed `M_AV(c=0)` vs `M_AV(c free)` BIC honestly as parsimony ($\ln 40 = 3.69$), and scoped Exp 31B honestly as a 6-run Sparse MoE FFN swap (`1.05M–4.31M` active, comparing `c=0` vs `c=1`).

---

## 2. Brutally Honest ICML 2027 & Award-Paper Verdict

| Evaluator / Round | Score / Decision | Honest Assessment |
|---|---|---|
| **Opposite-Family `claude` CLI — Round 1** | **4/10 (Reject)** | Flagged Lean 4 overclaiming, nonlinear Thm 2 rate, missing `M_AV(c free)` test, in-sample recovery, no new GPU runs. |
| **Opposite-Family `claude` CLI — Round 2** | **5/10 (Borderline: weak reject to low poster)** | Credited 40-run Exp 29, honest disclosures, SymPy/Lean scoping; penalized hardware confound, absence-of-evidence power, 1 architecture. |
| **Opposite-Family `claude` CLI — Round 3 (Pre-final-polish)** | **5.5/10 (Borderline: strict reviewer 5, sympathetic 6; ~25–35% pre-polish -> ~40% post-polish)** | Credited same-GPU Exp 31A, Exp 30 `UCL_95` & `c` CIs, Sparse MoE check, and official `icml2026.sty`; flagged Abstract overclaiming & conditional-bound framing (which we then fixed immediately). |
| **Honest Synthesized Verdict (Post-Round-3 Polish)** | **~5.5–6.0 / 10 (Borderline / Credible Poster, ~40–50% ICML 2027 acceptance odds; <2% Oral; ~0% Award)** | **Solid, extraordinarily rigorous, reproducible empirical-methodology paper, NOT an Oral or Best Paper Award contender** without larger-scale compute. |

### Exact Gap Between Current State (~40–50% Poster) and Strong Accept / Award

- **For Strong Accept (`7.5+`):**
  1. A matched-$D/N_{\text{nonemb}}$ ladder with `>= 5` seeds, `>= 8` widths, and `>= 2,000` steps at the smallest width so the deconfounded $\mathrm{UCL}_{95}$ is `< 0.05` nats and $M_{A_V}$ vs $M_1(c=0)$ is resolved cleanly without E5's $D/N$ gradient.
  2. A dual-$D$ design separating gradient steps from token count, tested against a preregistered quantitative rival (not zero-shift).
  3. Unanchored test-inversion equivalence with a preregistered margin.
- **For Award Contention (additionally):**
  1. Controlled scaling into the **`0.5B–7B`** regime (multi-node H100/H200 allocation).
  2. A genuinely distinct architecture family (e.g., Mamba/SSM or hybrid, not just an FFN swap) + a prospective large-scale prediction that a rival theory gets wrong.
