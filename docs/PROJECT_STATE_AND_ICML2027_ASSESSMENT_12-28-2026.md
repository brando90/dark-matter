# Project State & Brutally Honest ICML 2027 / Award-Paper Assessment (Round 5 — Final)

- **Date:** 12-28-2026 (As of 12-28-2026, updated after Round 5: Exp 34 [90/90 RTX A4000 runs: fixed-(bs,lr) data-repetition separation & 3-seed continuous `c` profiling on non-attention gated causal-conv], Exp 35 [40/40 RTX A4000 runs / 120 WSD-cooled evals: 8-width matched-$D/N_0$ + constant-steps $S=2{,}208$ ladder], official `icml2027.sty` migration, refreshed Ranked `README.md`, rebuilt `mega_tech_report.pdf`, and Round-5 Dual-Family QA)
- **Repository:** `brando90/dark-matter` (`main`)
- **Manuscript:** [`latex/icml2027_dark_matter/00_main_icml2027.pdf`](../latex/icml2027_dark_matter/00_main_icml2027.pdf) (official **`icml2027.sty` `2026/12/02 v2.0`** + `icml2027.bst`, `10` pages total, main body `<= 8` pages ICML limit, `0` Overfull boxes, `0` LaTeX errors, `83/83` `verify_paper_numbers.py`, `0` anonymity leaks across `.tex`, `refs.bib`, and `Theorems.lean`)
- **Mega Tech Report:** [`latex/mega_tech_report.pdf`](../latex/mega_tech_report.pdf) (15 chronological fragments covering Experiments `01–35`)
- **Ranked Impact Guide:** [`README.md`](../README.md) (Tiers 1–4, Ranks `#1–#17` covering Exps `00–35`)
- **QA Records:** `experiments/qa_agy_12-25-2026/` (R1), `experiments/qa_round2_12-25-2026/` (R2), `experiments/qa_round3_12-25-2026/` (R3), `experiments/qa_round4_12-27-2026/` (R4), and `experiments/qa_round5_12-28-2026/` (R5: dual-family `agy` + opposite-family external CLI)

---

## 1. What Round 5 Accomplished (All 4 Priority Upgrades Executed at `$0.00` Paid API Spend)

1. **Official `icml2027.sty` Migration:** Migrated `00_main_icml2027.tex` from `icml2026.sty` / `icml2026.bst` to official ICML 2027 (`icml2027.sty` `2026/12/02 v2.0`, 44th ICML Rio de Janeiro + `icml2027.bst`), with `0` Overfull boxes, `0` undefined refs, `0` anonymity leaks, and `83/83` verified numeric tokens.
2. **Experiment 34 (`experiments/34_data_repetition_and_conv_continuous_c_start_28Dec2026/`, preregistered on `main` at `2c4392e` prior to GPU launch; `90/90` identical RTX A4000 runs, `0` failures):**
   - **Part 34A (`60` runs: `4` widths `w=96..192` × `5` seeds × `3` matched-`(bs, lr)` arms, ZERO batch-size or LR confound):** Repeating the exact same $U = 12 N_0$ unique token pool $3\times$ ($S_0 \to 3 S_0$) reduces loss by **`-0.7135 [-0.7801, -0.6469]` nats (`20/20` negative, sign-flip $p < 10^{-5}$, `98.3%` of total shift)**, whereas replacing repeated tokens with $3\times$ fresh unique tokens ($U = 36 N_0$) at identical steps, batch size, and LR adds only **`-0.0121 [-0.0295, +0.0052]` nats (`14/20`, $p = 0.159$, `1.7%` share)** (pre-cooldown: `-0.7134` vs `-0.0034`). Cleanly closes Round-4 Criticals #1–#3.
   - **Part 34B (`30` runs: `5` smooth `d=w//32` widths `w=96..224` × `{tied, untied}` × `3` seeds on `NonAttentionCausalConvLM`, matched $D/N_0=20$, constant $S=2{,}048$):** Untying reliably helps (**`-0.0334 [-0.0381, -0.0286]` nats, `15/15`, $p = 6.10\times 10^{-5}$**), and continuous profiling pins **$\hat{c} = 0.0576$** (OOS fixed-$E$ `0.0599`) with untruncated $B=1{,}000$ 95% CI **`[0.0402, 0.0749]`** (width-clustered **`[0.0258, 0.0924]`**, `0%` at zero), while **$c = 1.00$ still fails `7.13×–8.14×` vs. `c=0` and `15.32×` vs. $\hat{c}$ strictly OOS**. Cleanly closes Round-4 Critical #4 by proving `c=1` failure is architecture-general while exact `c=0` (dense Transformers) vs. small `c ≈ 0.06` (gated causal-conv) is architecture-dependent.
3. **Experiment 35 (`experiments/35_deconfounded_matched_dn_const_steps_ladder_start_28Dec2026/`, preregistered at `2c4392e`; `40/40` identical RTX A4000 runs, `120` WSD-cooled evals, `0` failures):**
   - Simultaneously eliminates **both** $D/N_0$ gradients (`r ∈ {12, 24, 36}` exact to `±0.6%`) **and** step-count gradients (**identical $S \in \{1104, 2208, 3312\} \ge 2{,}000$ across all 8 smooth widths `w=64..288`, `95.1×` $N_0$ span**).
   - Control gate `G35-1` passes **`3/3`** at the `0.05`-nat margin (`4/30` joint iid, `4/30` joint cluster, `3/30` 1D `n=40` at real `RMS SD=0.0570`).
   - Whole-width wild-cluster LRT at $c=0$ fails to reject (`B=0`, `p=0.450` on `n=24` means / `0.430` on `120` runs) while $c=1$ still manufactures **`+0.6751` nats** (`1D r=24`) with zero $D/N_0$ or step confound.
   - Unanchored `r=24, S=2208` (`n=40`) bounds tighten **`>8×`** vs. Exp 29 (`> 0.50` $\to$ **`0.05–0.06` nats iid / `0.03–0.06` nats cluster**, `0.04` at $\delta=0.67$), while 2D `n=24` means give `0.18` (iid) / `0.44` (cluster), transparently disclosing negative unconstrained $\hat{B}=-0.2086$ and un-swept LR variance (`RMS SD=0.0570`, `w=288 SD=0.0146/0.0087`) across `bs=4..380`.
   - Also verified Porian `rw`/`owt2` TS unconstrained $\hat{B} = +0.0010 / +0.0016$ at $\delta=0.67$ (dead center on zero — zero negative-curvature artifact!).

---

## 2. Brutally Honest ICML 2027 & Award-Paper Verdict (Pending Round-5 Dual-Family QA Calibration)

| Round / Evaluator | Score / Decision | Honest Assessment |
|---|---|---|
| Round 1 (`claude` CLI) | `4.0/10` (Reject) | Flagged Lean scope, nonlinear Thm 2, `M_AV(c free)`, no new GPU runs. |
| Round 2 (`claude` CLI) | `5.0/10` (Borderline) | Credited 40-run Exp 29 & SymPy/Lean scoping; penalized hardware confound, absence-of-evidence power, 1 architecture. |
| Round 3 (`claude` CLI) | `5.5/10` (Borderline) | Credited Exp 31A same-GPU control, Exp 30 bounds/CIs, Sparse MoE, `icml2026.sty`. |
| Round 4 (`claude` CLI) | `5.5 -> 6.0–6.5/10` (Weak Accept / Solid Poster; ~45–50%) | Credited Exp 32 unanchored bounds & Exp 33 2×2/conv; asked for data-rep arm, continuous conv `c`, constant-steps 8w ladder. |
| **Round 5 (Post Exps 34–35 + `icml2027.sty` + Dual-Family QA)** | *Updated immediately below once Round-5 Dual-Family QA completes* | **Pre-QA estimate: `6.5–7.0/10` (Solid ICML 2027 Poster; ~60–70% accept odds); Oral `~2–5%`; Best Paper Award `< 1%` (NO).** Why still not Award: thesis remains a conditional null below `114M` parameters; Exp 35's tightest own-data `0.04–0.06` nat bound sits on negative unconstrained $\hat{B}$ with `0.057` un-swept LR RMS SD (whereas Porian's tuned surface has clean $\hat{B}=+0.001$ and `0.05–0.07` nats). |

*(Round-5 Dual-Family QA scores and final fixes will be appended to Section 3 right after QA completes.)*
