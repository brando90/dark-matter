**TLDR-start:** [dark-matter: ICML 2027 AC re-review] Re-review the revised manuscript and Experiment 29 (Exp 29) as a read-only Area Chair, with a score, flaws and polish items.

I didn't open `lib24.py`, `PREREG.md` or `out/summary.json`, and I didn't re-run anything. This review rests on the three files you named.

## 1. Revised score: 5/10, Borderline (weak reject to low-end poster). Up from 4.

**What improved**
- Exp 29 is a real new experiment: 40 GPU runs with a matched data-to-non-embedding-parameter ratio (D/N_nonemb ≈ 20), instead of more re-fitting of old data.
- The disclosure is more honest:
  - Seed noise rose 10× to 0.063 nats.
  - M_AV (the model with a separate amplitude per vocabulary) lost on the Bayesian information criterion (BIC).
  - The Lean 4 and SymPy claims are now scoped correctly.
- I re-derived Theorem 1's second-order coefficient, α(α+2η−1)/2, and it is correct. The global inequality L(N0(Nc)) > E + A·Nc^−α holds because N0 < Nc.

**What still blocks Spotlight, Oral or Award**
- The headline causal result is a comparison against a historical control, and a rival hypothesis would predict the same result.
- The paper's central conclusion is a failure to reject, from ladders with limited power. The paper's own minimum detectable effect is 70% power at seed SD 0.038, and Exp 29's SD is 0.063.
- The theorems are mostly reparametrization algebra, plus the point that more tokens lower loss.
- Everything sits at 1M–113M parameters on one architecture family.
- Prior work (Porian and Pearce) already attributes these anomalies to embedding counting and schedules.
- The paper packs 29 analyses into one dense, number-heavy 8 pages.

## 2. Remaining CRITICAL and MAJOR flaws

**CRITICAL**

1. **H29-3 is not a causal test, and its confirmation is near-tautological.**
   - The control is the old E5 run set (L40S GPUs), compared against Exp 29 (A4000 GPUs). The intervention is not randomized or run in the same batch.
   - The matched-D change also cuts steps (about 366 at w=128). So warmup, schedule and optimization horizon change together with D, and all of it is credited to G·D^−γ.
   - "L_E5 < L_Exp29" only says more tokens give lower loss, and any D-dependent law predicts that.
   - Spearman ρ = +1.000 on 5 points is nearly guaranteed: the predicted shift is identical across arms and monotone in width by construction, and the observed shifts are monotone too. No rival model's prediction is tested.
   - The "zero-shot" (G, γ) came from E5's joint fit, which contains half of the paired difference.
   - A real test would run both D regimes inside Exp 29 on the same hardware, or pre-register a rival model that predicts a different shift.

2. **Exp 29 undercuts abstract claim (2), "cross-vocabulary efficiency", and the abstract doesn't say so.**
   - With the D/N gradient removed, ΔV's trend is not significant (ρ = −0.50 on 5 points).
   - M_AV loses to M1(c=0) on BIC (−95.59 vs −98.04).
   - This suggests E5's ΔV decay and the "+28 BIC" for M_AV came from the D/N confound, which is mechanism (3). The text still reports (2) as an independent, measured artifact.
   - Theorem 2 also assumes A_V1 > A_V2. The fit then "finds" per-vocabulary amplitudes, so the argument is circular.

**MAJOR**

3. **Gate G29-3 is miscalibrated and cannot discriminate.**
   - The code hard-codes `sd=0.005`. Exp 29's measured seed SD is 0.063, about 12× larger. At the real noise, H29-2 would not pass.
   - The gate only plants the truth that the theory predicts, so it cannot fail, and it has no null or reverse planting.
   - The manuscript cites "20/20 on all 3 checks" but omits G29-1, which found 0/20 power for planted c=1 LRT on this design.

4. **H29-1 has no uncertainty.**
   - The tie effects are −0.0119 and +0.0028. With per-cell SD of about 0.045, the SE of a 5-width mean is about 0.03.
   - Nothing excludes the c ≈ 0.04 that E5 reported, whose CI of [0.02, 0.06] excludes 0. Reconcile that with the paper's "c=0".
   - The ΔBIC between c=0 and c free is 0.97 on cool and 0.79 on const, with n=20. That is a coin flip, not "beats". The ln(20) ≈ 3 penalty drives it.
   - Report a CI for c and a TOST equivalence test (two one-sided tests, for equivalence within a margin).
   - The "7.0×" RMSE inflation compares c=0 to a strawman c=1.

5. **Selective and inconsistent reporting.**
   - The code evaluates 8 arm×kind combinations (2 kinds × 4 arms). The paper reports "4/4 arms" and "20/20 cells", and RESULTS shows 5 hand-picked rows.
   - RESULTS says Theorem 3 predicts ">85%" of the shift. By its own table it is 71–86% at w=128 and 65–75% at w=160, and it under-predicts systematically at small widths.
   - Manuscript line 124 says Theorem 3 predicts −0.3773 nats of small-width depression. Exp 29's prediction for the same formula at w=128 is −0.996. Reconcile them.
   - The abstract says Exp 29 eliminates E5's "5.45× gradient". Exp 29 covers w ≤ 320, where the gradient is 3.13×.

6. **Theorem 1's asymptotic expansion is outside the data regime.**
   - The expansion needs y = cκN_c^−η ≪ 1. At w=128 with V=50k, the embeddings are about 6.5× the body (about 6.5M tied embedding parameters vs 1.05M non-embedding). So y is not small exactly where "dark matter" is claimed.
   - Only the weaker global inequality applies there.

7. **The thesis is an absence of evidence.** "No robust evidence requiring a second term" comes from low-power tests. Causal wording such as "decompose into four measurable artifacts" is only supported for (1) and (3), and (3) is weak per item 1. Item (4) is observational.

## 3. MINOR polish

- Markdown `**bold**` leaked into the LaTeX source at lines 175 and 262. It will print as literal asterisks.
- "28 analyses" appears in the intro and appendix text and in the ledger caption, but the ledger table has a row 29.
- The source is the `article` class with `lineno`, not the official ICML 2027 style file. Check the page limit.
- The abstract's 142-run range of 1.05M–113.5M parameters implies Exp 29 spans it, but Exp 29 covers only up to 12.5M.
- Add the hardware difference (L40S vs A4000), batch size and step counts for both pipelines.
- `run_exp29.py` computes the M1(c=0) BIC by hand but takes the others from `lib24`. Confirm the same k and n convention.
- BIC is computed on 20 seed-averaged cells, not 40 runs. State that.
- `kind` silently maps every non-"cool" eval to "const".
- The abstract is a wall of numbers. Cut it to about three claims.

**TLDR-end:** [dark-matter: ICML 2027 AC re-review] Score is 5/10 (Borderline), up from 4. Exp 29 is real and honestly caveated, but its causal test uses a historical control that a rival model would also satisfy. It also fails to replicate the cross-vocabulary mechanism (2), and the reporting is selective. I made no edits, as requested.
