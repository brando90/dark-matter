# Project State & Brutally Honest ICML 2027 / Award-Paper Assessment (Round 5 — Post Dual-Family QA)

- **Date:** 12-28-2026 (As of 12-28-2026, reconciled after Round-5 Dual-Family QA via `vals-codex` `gpt-6.3-astra high` + `agy` `gemini-4-carbon-high`)
- **Repository:** `brando90/dark-matter` (`main`)
- **Manuscript:** [`latex/icml2027_dark_matter/00_main_icml2027.pdf`](../latex/icml2027_dark_matter/00_main_icml2027.pdf) (official **`icml2027.sty` `2026/12/02 v2.0`** + `icml2027.bst`, `10` pages total, main body `7` pages $\le 8$-page ICML limit, mandatory **Disclosure of AI Assistance** added, `0` Overfull boxes, `0` LaTeX errors, `0` raw `\texttt`/colliding ticks in all 5 regenerated vector PDF figures, `0` anonymity leaks across `.tex`, `.bib`, `make_figures.py`, and `Theorems.lean`)
- **Mega Tech Report:** [`latex/mega_tech_report.pdf`](../latex/mega_tech_report.pdf) (15 chronological fragments covering Experiments `01–35`)
- **Ranked Impact Guide:** [`README.md`](../README.md) (Tiers 1–4, Ranks `#1–#17` covering Exps `00–35`, all figure numbers verified)
- **QA Records:** `experiments/qa_round5_12-28-2026/codex_round5_ac_qa.md` (`vals-codex` `gpt-6.3-astra high`) & `experiments/qa_round5_12-28-2026/agy_round5_qa.md` (`agy` `gemini-4-carbon-high`)

---

## 1. What Round 5 Accomplished (`130/130` New Controlled RTX A4000 Runs, `$0.00` Paid API Spend)

1. **Official `icml2027.sty` Migration + Mandatory ICML 2027 AI Disclosure:** Migrated from `icml2026.sty` to `icml2027.sty` (`2026/12/02 v2.0`), fixed `hyperref` loading order, removed `nosep`, added mandatory `\section*{Disclosure of AI Assistance}`, and fixed all figure-rendering bugs (`make_figures.py` raw `\texttt{...}`, colliding minor log ticks, Fig. 5 labels).
2. **Experiment 34 (`90/90` RTX A4000 runs, `0` failures; `PREREG.md` + trainer committed at `2c4392e` prior to GPU launch):**
   - **Part 34A (`60` runs, `4` widths × `5` seeds × `3` matched-`(bs, lr)` arms):** Extending training $3\times$ on repeated $U = 12 N_0$ tokens under the scaled WSD schedule drops loss by **`-0.7135 [-0.7801, -0.6469]` nats (`20/20` negative, exact $p = 1.91\times 10^{-6}$, `98.3% [96.1%, 99.9%]` path share)**, whereas replacing repeated tokens with $3\times$ fresh tokens ($U = 36 N_0$) under a strictly identical schedule (identical steps, warmup, cooldown, `bs`, `lr`) adds only **`-0.0121 [-0.0295, +0.0052]` nats (`14/20`, exact $p = 0.1578$, `1.7% [0.1%, 3.9%]`)**.
   - **Part 34B (`30` runs, `5` smooth `d=w/32` widths × `{tied, untied}` × `3` seeds on `NonAttentionCausalConvLM`, `D/N0=20, S=2048`):** Untying reliably helps (**`-0.0334 [-0.0381, -0.0286]` nats, `15/15`, $p=6.10\times 10^{-5}$**); in **strictly nested LOWO cross-tie OOS prediction (zero selection leakage)**, $c=1.00$ fails **`6.44×`** vs.\ $c=0.00$ (`0.2347` vs.\ `0.0364`) and **`9.24×`** vs.\ nested continuous $\hat{c}$ (`0.0254`; fixed `c=0.04` achieves `0.0205`), while descriptive continuous profiling gives $\hat{c}=0.0576$ (unclustered wild CI `[0.0402, 0.0749]`, `G=5` 32-state cluster caveat disclosed).
3. **Experiment 35 (`40/40` RTX A4000 runs, `120` WSD-cooled evals, `0` failures; `8` smooth widths `w=64..288`, `95.1×` $N_0$ span, matched $D/N_0 \in \{12, 24, 36\} \pm 0.62\%$ & constant $S \in \{1104, 2208, 3312\}$):**
   - **Honest mixed outcome reported in full:** At $c=0$, the primary 2D joint wild-cluster LRT fails to reject (`B=0`, tol-guarded $p=1.000$, raw `0.450`), **and** at $c=1.00$ the 2D joint LRT also fails to reject (`T=0.0742, p=0.440`, LOWO joint RMSE `0.0737` vs.\ `0.0776` at $c=0$; `H35-2` partial). Primary 2D joint unanchored bounds remain **`0.18` (iid) / `0.44` (cluster)** nats (`n=8` width means `0.32`/`0.39`; 1D `n=40` iid diagnostic `0.06`/`0.14` at $E \ge 1/0$ atop negative $\hat{B}=-0.2086$; uncalibrated 1D cluster variant with `23.3%` Type-I error audited and **rejected/removed**). `H35-3` (`<= 0.05` nats on own hardware) is **NOT MET** under an un-swept LR schedule (`RMS SD=0.0570` across `bs=4..380`), underscoring why per-width LR tuning (as in Porian TS, `0.04–0.07` nats with unconstrained $\hat{B}=+0.0010/+0.0016$) is essential.

---

## 2. Brutally Honest Dual-Family ICML 2027 & Award-Paper Verdict

| Evaluator / Round | Score (Pre-Fix $\to$ Post-Fix) | Acceptance Odds | Oral / Best Paper Award | Core Rationale |
|---|---|---|---|---|
| Round 4 (`claude` CLI) | `5.5` $\to$ `6.0–6.5/10` | `~45%–50%` | `< 2%` Oral / `~0%` Award | Credited unanchored Porian bounds & Exp 33 honesty. |
| **Round 5 Pass A — `agy` (`gemini-4-carbon-high`)** | `5.0/10` $\to$ **`6.5/10` (Weak Accept / Solid Poster)** | `~30–35%` $\to$ **`~60%–65%`** | `~1%–2%` Oral / **`< 0.5%` Award (NO)** | All `[C1]–[m4]` fixes applied (rejected uncalibrated 1D cluster test, fixed PDF figures, fixed Table 4 & README fig numbers). |
| **Round 5 Pass B — `vals-codex` (`gpt-6.3-astra high`)** | `4.0/10` (Reject) $\to$ **`5.0–5.5/10` (Borderline post-fixes)** | `5–15%` $\to$ **`25%–40%`** *(rising to `45%–65%` with prospective unseen-width extrapolation)* | `< 0.5%` Oral / **`< 0.01%` Award (NO)** | All `[C1]–[C5]` and `[M1]–[M5]` disclosure/scoping/nested-OOS/AI-disclosure fixes applied; skeptical AC wants a prospectively frozen larger-scale held-out extrapolation test & matched dense-vs-conv interaction. |
| **Honest Consensus Today (Post Round-5 Fixes)** | **`5.5–6.5 / 10` (Borderline to Weak Accept / Poster)** | **`~40%–55%` ICML 2027** *(strong **TMLR** `~75%–85%`)* | **Oral `< 2%`; Award `~0%` (NO)** | Genuine `9/10` empirical effort (`300` controlled runs) and a clear negative-results / accounting-sensitivity core, now stripped of every overclaim and reporting bug; still bounded to `<= 113.5M` $N_0$ with own-data un-swept cluster bounds at `0.32–0.44` nats. |

### Highest-Leverage Next Actions If Pushing From Borderline Poster (`~40–55%`) to Strong Accept (`~70%+`)
1. **[p 9/10] Prospectively frozen unseen-scale extrapolation test (`w = 512, 640, 768`, per-width LR-tuned):** Freeze $M_{A_V}(c=0)$, $M_1(c=1)$, and $M_{\mathrm{asym}}$ BEFORE running larger held-out widths and test paired extrapolation RMSE directly (directly answers Codex AC's "What would change my vote?").
2. **[p 8/10] Matched dense-vs-causal-conv architecture interaction study (`>= 6` widths, identical vocabulary/schedule/paired seeds):** Directly estimate $\hat{c}_{\text{conv}} - \hat{c}_{\text{dense}}$ with paired uncertainty rather than comparing unmatched protocols.
3. **[p 7/10] Fixed-warmup shared-checkpoint data-repetition rerun & abstract/narrative tightening:** Run `A_short_1x` vs `B_rep_3x` from identical step-$S_0$ checkpoints with matched cooldown branches, and streamline the abstract around a single central claim (moving RL Appendix B and full 35-experiment ledger strictly to supplementary).
