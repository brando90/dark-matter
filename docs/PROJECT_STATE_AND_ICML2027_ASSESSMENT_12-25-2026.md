# Project State & Brutally Honest ICML 2027 / Award-Paper Assessment (Round 4 — Final)

- **Date:** 2026-12-27 (updated after Round 4: Experiment 32 [unanchored test-inversion bounds & $B=1{,}000$ continuous `c` CIs], Experiment 33 [16 MPS runs: causal `2×2` tokens-vs-steps separation & non-attention gated causal-conv net], Ranked Experiment Impact Guide in `README.md`, and Round-4 Dual-Family QA via opposite-family `claude` CLI + `agy` CLI)
- **Repository:** `brando90/dark-matter` (`main`)
- **Manuscript:** `latex/icml2027_dark_matter/00_main_icml2027.pdf` (official `icml2026.sty` + `icml2026.bst`, `10` pages total, main body `<= 8` pages ICML limit, `0` Overfull boxes, `0` LaTeX errors, `64/64` `verify_paper_numbers.py`, `0` anonymity leaks across `.tex`, `refs.bib`, and `Theorems.lean`)
- **Mega Tech Report:** `latex/mega_tech_report.pdf` (covering Experiments 01–33)
- **Ranked Impact Guide:** `README.md` (Tiers 1–4, Ranks `#1–#15` covering Exps `00–33`)
- **QA Records:** `experiments/qa_agy_12-25-2026/` (R1), `experiments/qa_round2_12-25-2026/` (R2), `experiments/qa_round3_12-25-2026/` (R3), and `experiments/qa_round4_12-27-2026/` (R4: `claude_icml_r4_rescore.md`, `agy_round4_qa.md`)

---

## 1. What Round 4 Accomplished (Verified & Committed to `main`)

1. **Experiment 32 (`experiments/32_unanchored_test_inversion_equivalence_start_27Dec2026/`):**
   - Replaced Exp 30's $\hat{\alpha}_1$-anchored percentile bootstrap with **unanchored bootstrap profile-LRT test inversion** ($B=250$, $0.01$-nat grid, unrestricted residuals under $H_0(\Delta_0)$).
   - Control gate `G32-1` passed `5/5` checks directly at the `0.05`-nat margin (`2/30` Type-I error at both `SD=0.015` and real E5 `SD=0.0377`; `29/30` coverage at `0.08`; `28/30` 1D power & `28/30` 65-pt joint power) and quantified **`93.93%` (1D 10-pt) vs. `83.80%` (65-pt joint)** 1-term collinearity absorption of a `+0.05`-nat fast term.
   - Real unanchored bounds at $c=0$: **`0.04–0.07` nats** on Porian `rw` TS & `owt2` TS across $\delta \in [0.35, 1.00]$; **`0.01` nats** on cleaned Chinchilla ($\delta \ge 0.50$; `> 0.50` at $\delta=0.35$); **`> 0.50` nats** on noisy 5-width Exp 29.
   - Untruncated continuous $c \in [0, 1]$ DOF-scaled $B=1{,}000$ bootstrap 95% CIs collapse from $M_1(c)$ `[0.0197, 0.0593]` / `[0.0205, 0.0640]` to $M_{A_V}(c)$ **`[0.0000, 0.0234]`** (`14.1%` exact zero) / **`[0.0000, 0.0188]`** (`28.3%` exact zero).
2. **Experiment 33 (`experiments/33_tokens_vs_steps_2x2_and_ssm_architecture_start_27Dec2026/`, 16 MPS runs, total controlled runs now `170`):**
   - **Part 33A (`2×2` causal tokens $D$ vs. gradient steps $S$, 8 runs, 2 seeds/cell):** Clean low-noise contrasts show both a strong step effect (`-0.312 ± 0.018` nats at `D=12 N_0`) and a smaller token effect (`-0.132 ± 0.007` nats at `S=3072`; overall main effects `-0.3607` steps vs. `-0.0832` tokens, with noisy large-LR cell `d36_s1024` `SD=0.2747`), reframing small-scale fixed-batch shifts honestly as **training-horizon (steps + tokens)** confounds.
   - **Part 33B (Non-attention gated multi-scale causal-conv net, 8 runs, 4 widths, positive DOF):** Full embedding counting (`c=1`) still fails by **`4.86×`** strictly-OOS cross-tie RMSE (`0.2545` vs. `0.0524` for `c=0`), while shallow conv-net untying modestly helps on `4/4` widths (`-0.0580` to `-0.0301`, mean `-0.0437` nats), allowing `c=0.04` (`0.0346`) to edge exact `c=0`.
3. **Ranked Experiment Impact Guide in `README.md`:** Added Tiers 1–4 (`#1–#15`) ranking all 34 experiments by ICML 2027 acceptance impact with clickable links, paper placements, verified results, and rationales.
4. **Round-4 QA Manuscript Alignment (`00_main_icml2027.tex`):** Applied all 4 of `claude` AC's critical alignment rewrites (training-horizon framing in Abstract/Fig. 1b/Guideline 2, clean `2×2` contrasts, architecture-general `c=1` failure framing in Abstract/Guideline 1, and bootstrap test-inversion / causal-conv naming).

---

## 2. Brutally Honest ICML 2027 & Award-Paper Verdict

| Evaluator / Round | Score / Decision | Honest Assessment |
|---|---|---|
| **Opposite-Family `claude` CLI — Round 1** | **4/10 (Reject)** | Flagged Lean 4 overclaiming, nonlinear Thm 2 rate, missing `M_AV(c free)` test, in-sample recovery, no new GPU runs. |
| **Opposite-Family `claude` CLI — Round 2** | **5/10 (Borderline: weak reject to low poster)** | Credited 40-run Exp 29 & SymPy/Lean scoping; penalized hardware confound, absence-of-evidence power, 1 architecture. |
| **Opposite-Family `claude` CLI — Round 3** | **5.5/10 (Borderline)** | Credited Exp 31A same-GPU control, Exp 30 bounds/CIs, Sparse MoE, and official `icml2026.sty`. |
| **Opposite-Family `claude` CLI — Round 4** | **5.5/10 pre-rewrite $\to$ 6.0–6.5/10 post-rewrite (Weak Accept / Solid Poster; ~45–50% acceptance odds)** | Explicitly stated: *"Round 4 ran the right experiments... With text-only fixes [Criticals 1–4, now applied] this is a 6 to 6.5... Acceptance: about 45–50%."* |
| **Oral / Best Paper Award Viability** | **<2% Oral; ~0% Award** | Thesis is a conditional null below `114M` parameters; tightest unanchored bounds (`0.04–0.07` nats) rest on third-party Porian tuned surfaces while own deconfounded 5-width bound is `> 0.50` nats. |

### Highest-Value Optional Future Work (If Pushing Beyond Poster to Strong Accept / Award)
1. **Data-repetition arm at fixed steps & batch size** (varying unique tokens at identical `S`, `bs`, and `lr`) for the cleanest possible separation of tokens from steps across `>= 3` widths and `>= 5` seeds.
2. **Matched-$D/N$ + controlled-steps ladder (`>= 5` seeds, `>= 8` widths, `>= 2,000` steps at $w_{\min}$)** so our own deconfounded unanchored bound drops `< 0.05` nats.
3. **Continuous `c` profiling on the non-attention conv net (`>= 3` seeds)** and **`0.5B–7B` scale** (multi-node H100/H200) for Award contention.
