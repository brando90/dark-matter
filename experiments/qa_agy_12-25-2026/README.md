# Independent Antigravity (`agy`) QA Report & Dispositions (12-25-2026)

As of 12-25-2026.

## Reviewers & Scope

1. **Pass A (`pass_a_exps24_26_code_qa.md`, exit 0):** Independent read-only Antigravity (`agy`) CLI code/math QA of `lib24.py`, `lib25.py`, and `part_b_crosscorpus.py`.
2. **Pass B (`pass_b_icml2027_ac_qa.md`):** Independent read-only Antigravity (`agy`) CLI adversarial ICML 2027 Area Chair & Reviewer 2 audit of `latex/icml2027_dark_matter/00_main_icml2027.tex`, `refs.bib`, `00_main_icml2027.pdf`, `make_figures.py`, and `experiments/RESULTS.md` (hit 4m print timeout on the final sentence of the Best-Paper paragraph after delivering the full Executive Verdict, score, and prioritized kill-shot list).
3. **Pass C (`pass_c_codex_crossfamily_qa.md`):** Attempted cross-family read-only Codex CLI (`gpt-6.3-astra`, `xhigh`) pass; blocked by OpenAI ChatGPT usage limit (`resets Dec 27th, 2026 12:19 AM`). Reported transparently.

## Dispositions of Verified Findings

### Pass A (Code & Math QA — 1 CRITICAL, 5 MAJOR, 3 MINOR)
- **CRITICAL (`lib25.py` `lam` vs `sqrt(lam)`):** FIXED. Switched to variance-preserving $\sqrt{\hat{\lambda}_w}$ and exact James-Stein factor $(m_w - 3)/(m_w - 1)$ so $\mathrm{Var}(y_{\mathrm{shrunk}}) = \tau^2$. Reran `run_controls.py` and `run_real.py`: `G25-1` STILL PASSES (`38/40` and `37/40` coverage; `w96` median bias `-0.0106 nats`, inside `±0.015`); `G25-2` (`40/40`) and `G25-3` (`20/20`) PASS; real-data `Delta_small` updated to `+0.2324 [+0.1720, +0.2971]` and `+0.5259 [+0.4626, +0.5901]`.
- **MAJOR (`lib25.py` uncoupled noise & `+Z` bootstrap CI):** FIXED. Reused exact width noise bank `eps_by_w[w][:, local_j]` for variant draws (preserving $\mathrm{Cov}(y_j, \mathrm{top}_k(y_w))$) and switched to pivotal `-Z` bootstrap intervals (`corr - (draws_bias - mean)`).
- **MAJOR (`lib24.py` fixed-`c` `k` count):** FIXED. `fit_m1_1d` (`|V|+2`), `fit_joint_m1` (`|V|+4`), and `fit_joint_m2` (`|V|+6`) now count only free parameters; `+1` for profiled `c` is added exclusively in `profile_m1_1d` and `profile_joint_m1`. All profiled `M1(c)` vs `M_AV(c=0)` BIC numbers are unchanged.
- **MAJOR (`part_b_crosscorpus.py` `fast=False` vs `fast=True` optimizer mismatch & cluster-leverage adjustment):** FIXED. Matched optimizer settings (`fast=True`) identically between `T_obs` and bootstrap `Tb`, and applied `sqrt(G / max(G - 3, 1))` cluster-leverage adjustment to null residuals; reran `part_b_crosscorpus.py`.
- **MINOR (`lib24.py` $\sigma^2$ in `k`, `part_b_crosscorpus.py` Chinchilla `round(log10(N), 2)` bins):** Noted; $\sigma^2$ cancels identically in $\Delta\mathrm{BIC}$, and Chinchilla Figure 4 reconstructions lack trajectory IDs (`T = 3.1e-7, p = 1.000`).

### Pass B (ICML 2027 Area Chair / Reviewer 2 Audit — 5 CRITICAL/MAJOR)
- **CRITICAL (Anonymization leak `"Anarres"` in Figure 3b & `.tex`):** FIXED. Scrubbed `"Anarres"` from `make_figures.py` and `00_main_icml2027.tex`, regenerated `fig3_lrt_and_rl_h6.pdf`, and added `"anarres"` to `verify_paper_numbers.py` `FORBIDDEN` (`0` leaks).
- **CRITICAL (Two numeric typos: `b_bs = +0.461` -> `+0.403`; `6.5×` -> `5.45×` `D_ref/N_nonemb`):** FIXED across `00_main_icml2027.tex`, `experiments/24_.../results.md`, `experiments/RESULTS.md`, and `latex/results/24_e5_deconfounding.tex`, and added both to `verify_paper_numbers.py`.
- **CRITICAL (Overstated `"26 preregistered"` claim):** FIXED to `"26 experiments (15 preregistered and controls-first, 11 exploratory)"`, plus explicit disclosure of Exp 25's James-Stein refinement.
- **MAJOR (Section 4 vs Section 5 `c=0` alignment + Table 2 completeness + pooled 120-pt LRT disclosure):** FIXED. Added Forward RMSE and `tied-8k` Joint row to Table 2, explicitly disclosed pooled 120-pt `M1` LRT (`T = 15.65, p = 0.0033`, bound-pinned `delta = 4.0`), and led Section 5 with `N_nonemb` (`c = 0`) Huber (`+37.4%` tiny-end RMSE cut) alongside `N_e5_p2`.
- **MAJOR (ICML author-year citations, `arXiv:2410.11840` authors, Related Work, `100+2` E5 denominator):** FIXED (`natbib` author-year, `Choshen, Zhang, Andreas`, `\section{Related Work}`, exact `100` main-design + `2` tokenizer-control runs). Official ICML 2027 `.sty` + line numbering remains a pre-submission step once released.
