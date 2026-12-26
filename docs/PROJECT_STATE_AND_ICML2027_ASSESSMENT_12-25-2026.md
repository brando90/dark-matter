# Project State & Brutally Honest ICML 2027 / Award-Paper Assessment (Round 2 — Final)

- **Date:** 2026-12-25 (updated after Round 2: Experiments 27, 28, 29 [40 new GPU runs on SNAP `mercury2`], and Dual-Family QA via `agy` CLI + opposite-family `claude` CLI)
- **Repository:** `brando90/dark-matter` (`main`)
- **Manuscript:** `latex/icml2027_dark_matter/00_main_icml2027.pdf` (exact ICML `6.75in × 9.0in` text block, `lineno` line numbers, `<= 8` pages main body, `0` Overfull/warnings/errors, `42/42` `verify_paper_numbers.py`, `0` anonymity leaks)
- **Mega Tech Report:** `latex/mega_tech_report.pdf` (covering Experiments 01–29)
- **QA Records:** `experiments/qa_agy_12-25-2026/` (Round 1) and `experiments/qa_round2_12-25-2026/` (Round 2: `agy_code_math_qa.md`, `claude_icml_ac_qa.md`, `claude_final_rescore.md`)

---

## 1. What Round 2 Accomplished (Verified & Committed to `main`)

1. **Experiment 27 (`experiments/27_asymmetric_hparam_law_and_c0_unified_recovery_start_25Dec2026/`):**
   - Globally convex $C^1$ asymmetric piecewise-quadratic mistuning law `M_asym` ($k=13$, nesting `M_quad`), unified at our recommended **`c = 0` (`N_nonemb`)** count.
   - `3/3` unit tests PASS (convexity across 50,000 random pairs, exact nesting, `0/566` run overlap with Porian's disjoint `tuned/short/const` baseline) and `2/2` synthetic controls PASS (`G27-1`, `G27-2`).
   - On Porian `rw` (`n=566`) at `c=0` (Huber): cuts held-out tiny RMSE **+33.5%** (`0.2096 -> 0.1394`), large RMSE **+11.5%** (`0.1386 -> 0.1227`), 7-fold LOWO-CV **+18.5%** (`0.1786 -> 0.1456`); strictly out-of-sample (LOWO-CV, leak-free after `agy` QA catch!) removes **44.8%** (`bs=64`) and **55.4%** (`bs=128`) of raw tiny-vs-large excess against Porian's completely disjoint `tuned` baseline (**69.4% / 97.3%** against the JS-calibrated sweep envelope). Under `N_e5_p2` L2, cuts large RMSE **+31.0%** (`0.1399 -> 0.0965`).
2. **Experiment 28 (`experiments/28_analytical_dark_matter_theorems_and_empirical_verification_start_25Dec2026/`):**
   - Formalized Theorems 1–3 with exact continuous real-exponent ($\alpha,\gamma,\eta > 0$) symbolic verification in **SymPy** (`3/3`, catching exact `+2*eta - 1` coefficient and proving exact global limits $\lim_{x \to 0^+,\infty} g(x) = 0$) and five elementary cleared-denominator integer-exponent monotonicity lemmas in **Lean 4** (`Theorems.lean`, exit 0, `0 sorry`, strictly scoped without overclaiming).
   - Added controlling comparison requested by `claude` AC: **`M_AV(c=0)` beats `M_AV(c free)` (`c_best=0.005`) on BIC by `+3.01` (`cool@20`) and `+3.47` (`const@20`)**, and exact nonlinear `brentq` $\hat{c}_{\text{eff}}(w)$ grows **`4.90×` (`rho=0.9879`) / `4.11×` (`rho=0.9758`)**.
3. **Experiment 29 (`experiments/29_matched_dn_causal_gpu_ladder_start_25Dec2026/`):**
   - Trained **40/40 new GPU models (`0` failures)** on 9 NVIDIA RTX A4000 GPUs (SNAP `mercury2`) across E5 Phase 1's exact 5 widths (`w128..w320`, `1.05M–12.5M`) × `tied/untied` × `bpe8k/neox` × `2 seeds` with identically matched `D_ref / N_nonemb ∈ [20.001, 20.041]`.
   - **Theorem 1:** Doubling embeddings via untying changes loss by `-0.0119` (`neox`) / `+0.0028` (`bpe8k`) (hurting in `3/5` widths each), while `c=1` inflates pooled `tied+untied` RMSE **`7.0×` on `neox`** (`0.0514 -> 0.3587`) and **`2.5×` on `bpe8k`** (`0.0728 -> 0.1845`).
   - **Theorem 3:** Paired `L_E5(w) - L_Exp29(w) < 0` on all `20/20` cells (`cool` & `const`), shrinking strictly monotonically from `-1.277 nats` (`w=128`) to `-0.219 nats` (`w=320`) with MAE `0.108–0.186 nats` against E5's joint $(G, \gamma)$ formula.
   - **Honest short-budget finding:** Matching `D = 20 N_nonemb` reduces `w=128` to `366` steps, increasing seed-to-seed SD `10×` (`0.0634` vs `0.006 nats`), making 5-width `M_AV` vs `M1(c=0)` inconclusive (`BIC -95.59 vs -98.04`, while `M1(c=0)` is slightly preferred over `M1(c=0.0108)` by `+0.97` BIC).
4. **Dual-Family QA (`agy` CLI + opposite-family `claude` CLI):**
   - Caught and fixed **every** verified critical/major bug (in-sample Exp 27 penalty leakage -> strictly OOS LOWO-CV; reversed integer Bernoulli lemma -> removed; exact nonlinear Theorem 2 hump-shaped limit -> proved & solved via `brentq`; `M_AV(c free)` controlling test -> added; literal `**bold**` asterisks in LaTeX -> fixed; exact ICML `6.75in × 9.0in` text block -> applied).

---

## 2. Brutally Honest ICML 2027 & Award-Paper Verdict

| Evaluator | Score / Verdict | Honest Assessment |
|---|---|---|
| **Opposite-Family `claude` CLI (Round 2 Initial, Pre-Fix & Pre-Exp 29)** | **4/10 (Borderline leaning Reject)** | Flagged Lean 4 overclaiming, nonlinear Theorem 2 rate, missing `M_AV(c free)` test, in-sample recovery, and promised-only Exp 29. |
| **Opposite-Family `claude` CLI (Round 2 Final, Post-Exp 29)** | **5/10 (Borderline: Weak Reject to Low-End Poster)** | Credited real 40-run GPU intervention, honest disclosures, and fixed SymPy/Lean scoping; still penalized historical E5 control (L40S vs A4000), small scale (`1M–113M`, 1 architecture), absence-of-evidence power limits, and overlap with Porian/Pearce. (Literal `**bold**` and scope typos it caught were fixed immediately afterward.) |
| **Our Synthesis (Honest Calibrated Estimate Post-Final-Polish)** | **~5.5–6.5 / 10 (Borderline Accept / Solid Poster; ~55–65% ICML 2027 acceptance odds once official `icml2027.sty` is swapped in)** | **Not an Oral or Best Paper Award contender** as currently scaled, and we should not pretend otherwise. |

### Why It Is a Credible ICML 2027 Poster — and Exactly What Still Blocks Spotlight / Oral / Award

1. **Scale (`1M–113M`, 1 architecture family):** To win an ICML Oral or Award in scaling laws, reviewers expect controlled evidence spanning at least **`0.5B–7B`** (or `>= 3` orders of magnitude in $N_{\text{nonemb}}$) across at least **two distinct architecture families** (e.g., dense Transformer + MoE or Mamba/hybrid) — which requires multi-node H100/H200 allocation beyond our single-node A4000/L40S budget.
2. **Same-hardware randomized $D$-regime intervention & $\ge 5$ seeds at tiny widths:** Exp 29 used historical E5 (L40S) as the $D = 20 N_{\text{ref}}$ arm and showed that `D = 20 N_nonemb` at `w=128` (`366` steps) has `0.0634 nat` seed SD, requiring `>= 5` seeds (or `D = 40 N_nonemb`) to separate `M_AV` from `M1(c=0)` cleanly on a single matched-hardware cohort.
3. **Novelty framing & density:** Porian et al. (2024) and Pearce & Song (2024) already identified embedding counting and schedules; to push from a `5.5–6.5` Poster into `7.5+` Spotlight territory, the human authors should tighten the narrative around **one crisp central story** (e.g., cutting the 29-experiment ledger feel into 3 surgical findings + equivalence bounds / TOST upper limits on $B$ in nats at the smallest scale) and swap in the official `icml2027.sty` once released.
