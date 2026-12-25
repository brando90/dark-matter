# Project State and Brutally Honest ICML 2027 Assessment (`brando90/dark-matter`)

As of 12-25-2026.

## 1. Executive Verdict

- **Can this submit to ICML 2027 (late January 2027)?**
  - **Yes, as a solid Poster (`6.0–6.5 / 10`)**, *after* dropping the newly built, QA-audited draft (`latex/icml2027_dark_matter/00_main_icml2027.tex`) into the official ICML 2027 LaTeX template (with line numbers) once released and optionally tightening Section 5/Section 6.
  - **Is it an ICML Best Paper or Oral award paper right now?** **No — brutally honestly: `0%` chance of Best Paper and `<5%` chance of Oral on existing data.**
- **Why this is now a real, defensible ICML Poster (up from `3.5 / 10` before today's sprint + QA fixes):**
  1. **Mechanistically resolved E5 (`Exp 24`):** All `102` Sherlock L40S runs (`100` main-design + `2` tokenizer controls, `528` evals across 10 widths `w128..w704`) are no longer `undetermined`. On single-arm 10-width ladders, counting embeddings (`c = 1`) *manufactures* a spurious second power-law term (`p = 0.0459`, `p = 0.0100`) that disappears completely under `N_nonemb` (`T = 0.0, p = 1.0`). Pooled positive `c` (`0.016–0.039`) is shown to be a cross-vocabulary tokenization-efficiency artifact (`Delta_V(w)` shrinks monotonically, Spearman `rho = -1.000, p = 6.65e-64`), and zero-embedding `M_AV(c = 0)` beats `M1(c)` by `dBIC = +28.4` to `+33.5` and `-30.2%` to `-30.9%` 10-fold LOWO-CV RMSE. E5's negative reverse-ladder `P3` residual is traced to its `5.45×` `D_ref/N_nonemb` overtraining gradient (`143.15` at `w128` vs `26.25` at `w704`).
  2. **Calibrated Porian sweep + convex quadratic recovery (`Exp 25`):** James-Stein empirical-Bayes calibrated `top-6` envelope eliminates Exp 23's `-0.048` nat `w96` null bias (`28×` cut to `-0.0017` nats, coverage `38/40` and `37/40`), confirming `+0.2318` and `+0.5253` nats fixed-recipe excess. Convex PSD `M_quad` eliminates Exp 23's `4.830` blow-up, cuts tiny-end RMSE by `37.4%` under Huber loss at `c = 0` (`N_nonemb`), and removes `97.1%` / `66.1%` of fixed-recipe tiny excess under `N_e5_p2`.
  3. **Whole-width wild-cluster confirmation + LRT frontier + RL boundary (`Exp 26`):** Under a calibrated whole-width Rademacher wild-cluster bootstrap (`G26-B`: `2/20` null, `20/20` planted at AR(1) `rho = 0.8`), zero second term is detected at `c = 0` across Porian `owt2` (`p = 0.230`), Porian `rw` (`p = 0.400`), and clean Chinchilla (`n = 234`, `p = 1.000`), while positive `c` monotonically manufactures `T_obs` up to `29.92–31.11` (`p = 0.005`). Across `1,280` synthetic ladders, `log_param` caps worst-cell Type-I error at `0.075` across both additive and multiplicative noise. On 32 Qwen3 Base math RL trajectories, pure `(N, step)` power laws incur `9.52` pp RMSE (`B_fast = 0`) vs `2.29` pp for starting-policy probes `(rho, H)`, settling the Anarres `#122` RFC merge gate as `FALSE`.

## 2. Exact Gap to Spotlight / Oral (`7.5–8.0 / 10`) and Best Paper (`9+ / 10`)

Synthesizing our own audit and the independent Antigravity (`agy`) Area-Chair review (`experiments/qa_agy_12-25-2026/pass_b_icml2027_ac_qa.md`):

1. **Flagship GPU design confound (biggest gap to Spotlight/Oral):** E5's `D_bytes = 20 * N_ref * bpt_ref` schedule built a `5.45×` `D_ref/N_nonemb` overtraining gradient into the 102 runs, and Phase 2 (`w384..w704`) has only 1 seed per cell and 2 arms (`untied-50k`, `tied-8k`). A single clean, multi-seed (`>= 3` seeds) **matched-`D/N_nonemb = 20` GPU factorial** across `w128..w704` with full `tied × untied × {8k, 50k}` at large widths would eliminate every design caveat in Section 4.
2. **Hyperparameter law under `c = 0` (`N_nonemb`):** Section 4 recommends `c = 0` (`N_nonemb`), where L2 `M_quad` suffers outlier leverage (`-18.7%`) while Huber `M_quad` achieves `+37.4%` tiny-end RMSE cut. Extending `M_quad` with an asymmetric divergence-wall term (e.g., exponential or piecewise-quadratic upper LR wall) so it passes `>= 30%` on BOTH tiny and large ends under `c = 0` would make Section 5 airtight.
3. **Scope decision on RL (Section 6 / Exp 26C):** On 3 training scales (`1.7B, 4B, 8B`), a 5-parameter 2-term `N` law is under-identified. For ICML 2027, either keep Section 6 explicitly framed as a narrow negative boundary / post-training contrast (as currently written) or cut it to the Appendix if Reviewer 2 views a 3-scale single-family RL section as tacked on.
4. **Gap to Best Paper (`9+ / 10`):** Negative/diagnostic scaling-law papers win Best Paper only when paired with a clean analytical derivation (e.g., proving why `Delta_V(w) ~ N_nonemb^(-alpha)` and how `c > 0` induces positive second-derivative curvature) AND validation across multiple architectures/tokenizers up to frontier-relevant scales (`>= 1B–7B`).

## 3. QA Summary (`experiments/qa_agy_12-25-2026/`)

- **Independent `agy` Area-Chair / Reviewer 2 audit (`pass_b_icml2027_ac_qa.md`):** Caught 5 CRITICAL/MAJOR issues in the first draft — all 5 fixed and verified (`verify_paper_numbers.py` `23/23`, `0` anonymity leaks, `0` Overfull, `0` warnings/errors):
  1. Scrubbed internal project name `"Anarres"` from `fig3_lrt_and_rl_h6.pdf` and `00_main_icml2027.tex`, and added `"anarres"` to `verify_paper_numbers.py` `FORBIDDEN`.
  2. Fixed `b_bs` (`+0.461 -> +0.403`) and `D_ref/N_nonemb` ratio (`6.5× -> 5.45×`) across the manuscript, `Exp 24 results.md`, `RESULTS.md`, and `mega_tech_report.pdf`.
  3. Corrected preregistration count (`"26 experiments (15 preregistered and controls-first, 11 exploratory)"`) and disclosed Exp 25's James-Stein refinement.
  4. Added Forward RMSE and `tied-8k` Joint row to Table 2, explicitly disclosed pooled 120-pt `M1` LRT (`p = 0.0033`, bound-pinned `delta = 4.0`), and aligned Section 4 (`c = 0`) with Section 5 (highlighting `N_nonemb` Huber `+37.4%`).
  5. Switched citations to ICML author-year (`natbib`), fixed `arXiv:2410.11840` authors (`Choshen, Zhang, Andreas`), added Related Work, and stated the exact `100` main-design + `2` tokenizer-control E5 denominator.
- **Cross-family Codex (`gpt-6.3-astra`) attempt:** Blocked by OpenAI ChatGPT usage limit (`resets Dec 27th, 2026 12:19 AM`); logged honestly in `experiments/qa_agy_12-25-2026/README.md`.
