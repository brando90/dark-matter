**Verdict:** I would score this **4/10, Borderline leaning Reject**. After a rewrite that cuts the overclaims it could reach a weak Poster. It is not an Oral or Award contender.

I confirmed that `lean Theorems.lean` compiles with exit 0 on Lean 4.18.0. The SymPy script runs real symbolic series and derivative asserts. The Table 3 and Table 4 percentages, BIC differences, and counts reproduce arithmetically. The problems are scope and inference, not arithmetic.

## (1) Why not Oral or Award

- **Thin theory.** Theorem 1 is a first-order Taylor reparametrization of a one-term law. Theorem 3 says more tokens give lower loss. Theorem 2 assumes its own conclusion (see C2). None of this is deep.
- **The headline claim is weakly supported.** "No dark matter" rests on non-rejections with unreported power, on fragile counting conventions, and on one confounded 102-run experiment whose clean follow-up (Experiment 29) is not finished (lines 309 and 310).
- **Four loosely coupled mechanisms.** The paper reads as an experiment ledger, not one decisive result. The abstract alone is about 400 words.
- **Weak novelty.** Embedding counting (Porian, Pearce) and the D/N confound are already known. The recommendation to count `N_nonemb` is not new.
- **Likely format desk-reject.** It uses `article` with custom margins (lines 3, 17), `\resizebox` tables, and `\linenumbers`, not the official ICML style file. The text block is about 7.2 × 9.4 in against ICML's 6.75 × 9 in.

## (2) CRITICAL issues

**C1. Lean scope is overclaimed (abstract line 36, contribution 1 at line 57, Appendix C at line 371).**
- "Three theorems machine-verified in … Lean 4" is false. `Theorems.lean` contains none of Eq. (`thm1`), the coefficient `αAcκ_V`, the exponent `α+η`, the 2nd-order term, `c_eff ∝ N0^η`, or Eq. (`thm3`). All statements are over `Nat` with integer exponents `k ≥ 1`.
- The paper's exponents are real and in (0,1): α≈0.34, γ≈0.34–0.38, η=2/3. None are representable in the Lean file.
- Lean 1b (lines 47–73) is integer Bernoulli, `(N0+d)^k ≥ N0^k + k d N0^{k-1}`, which is the convex case. For the paper's α∈(0,1), `(1+x)^α ≤ 1+αx` is concave, so the inequality points the other way. Calling it "the exact linear-in-c lower bound" misdescribes the real quantity.
- The comments claim "equivalently A/N0^k − A/N_c^k > 0" (lines 31–32, 126–129). Lean never proves the division equivalence. In `Nat`, `/` is floor division, so the equivalence is not even true there.
- Every lemma is a one-liner over `Nat.pow_lt_pow_left` plus `Nat.mul_lt_mul_of_pos_left` (lines 12–26 re-prove a core lemma).

**C2. Two Lean theorems assume their conclusions.**
- `theorem2_no_constant_c` (lines 95–103) takes `ca·Nb^η = cb·Na^η` as a hypothesis. That is the proportionality `c_eff ∝ N0^η`, the paper's conclusion. Lean only shows that `ca < cb` follows from it. It also requires `η ≥ 1` (line 93), excluding η=2/3.
- `theorem3_overtraining_ratio_strict_decay` (lines 111–121) takes `Eb·Na < Ea·Nb` (embedding fraction decreasing) as a hypothesis. That is the conclusion in cleared-denominator form. It never encodes `E = κ N^{1-η}`.
- The real Theorem 2 premise, `L_V = E + A_V N0^{-α}` with a shared α, is an assumption. The data used to "confirm" it (R²=0.958 and 0.968, lines 126 and 173) is the same data used to motivate it, and the fitted slope is never compared to −α.

**C3. The "confirming" evidence for Theorem 2 contradicts its predicted rate (line 126, Fig. 4a, line 119).**
- Theorem 2 predicts `c_eff ∝ w^{3η} = w²`. Over w=128→704 (5.5×) that means about 30× growth.
- Observed growth is 4.28×, an effective exponent of about 0.85. That is not "confirmation".
- Only monotonicity (ρ=0.964) is reported, and no CIs on `c_eff(w)`.
- `c_eff` is Δ_V divided by a tiny quantity. Δ_V falls to 0.0506 at w=704, and the quoted noise SD is 0.0377 (G24-2, line 171). That is a signal-to-noise ratio of about 1.3, on single-seed Phase-2 points (line 309).
- The reported p=6.65e-64 (line 173) and p=7.3e-6 (Fig. 4a) look like t-approximations on pseudo-replicated or non-independent points. An exact permutation p-value for n=10 is at best 2/10! ≈ 5.5e-7.

**C4. "Preregistered empirical criteria 1, 2 and 4" are vacuous or circular (line 126).**
- Criterion 1: η̂≈0.63–0.65 is parameter-count arithmetic (N_emb ∝ V·w versus N0 ∝ w³), not a test.
- Criterion 2: Spearman ρ=1.000 between the analytic RMS excess and `T_obs(c)` across a handful of c values (Table 5 has 5) is trivial. Any two monotone functions of c give 1.000.
- Criterion 4: it plugs in (G, γ) fitted on the same E5 data and then "predicts" the residual on that data. Predicted −0.3773 versus observed −0.0644 is also unexplained. The same criteria were designed after Experiments 24–27, all dated 25Dec2026.

**C5. Table 3 (lines 186–191) contradicts the narrative, and the abstract cherry-picks.**
- On untied-50k, the supposedly spurious `c=1` fits forward 3× better than `c=0` (0.0351 vs 0.1119). The c=0 model's forward RMSE of 0.11–0.12 nats is larger than Δ_V itself.
- On tied-8k, `c=1` has reverse RMSE 0.0235 versus 0.1023 for `c=0`.
- The "Joint" fix does not hold on tied-8k: forward RMSE 0.2833, reverse mean −0.0732. It also worsens forward RMSE on untied-50k (0.1119→0.1472). The abstract and line 174 cite only the untied-50k reverse gain (0.0756→0.0169).
- A c=0 model with a systematic misfit is exactly what a missing term looks like. Calling it "null" is circular.

**C6. The null results are not evidence of absence.**
- `T=0.00, p=1.000` (line 172) is a boundary artifact. The fit returns B=0, so T=0 and the bootstrap p is 1 by construction.
- Power is never reported for a physically plausible B. G24-2 shows only 14/20 detections at real noise (line 171). G26-B uses 20 null and 20 planted ladders, which cannot resolve a 5% size (2/20 observed, line 273).
- "Confirms zero second term" (line 60) and "yields null detections everywhere" (line 38) are overclaims. An equivalence test or an upper confidence limit on B (in nats at the smallest N) is needed.

**C7. The `c=0` null is knife-edge, and `c=0` was chosen post hoc (Table 5, lines 286–287).**
- Porian `rw` at E≥1 flips from p=0.400 at c=0 to p=0.035 at c=0.0166, with only 1.7% embedding weight.
- The paper's own free-`c` fit gives `c=0.0387 [0.0198, 0.0607]` (line 162), which excludes zero.
- At E≥0, p=0.085 and 0.095 (line 274). The "E≥1.0 physical floor" was introduced after the Experiment 21 E=0 boundary issue.
- The test mainly detects misspecification of the counting convention. "c=0 is right because the null holds" and "no dark matter because c=0" support each other circularly.

**C8. The confounded design is the causal basis, and it is unresolved.**
- E5 has a 5.45× D/N gradient (line 174). The decisive matched-D/N experiment (Experiment 29) is only promised (line 309). The abstract and Theorem 3's "provably", "guarantee" and "strictly negative reverse-ladder residuals" are stronger than this.
- Δ_V is `tied-8k − untied-50k` (line 167). It toggles vocabulary and tying at once, so it cannot isolate Theorem 2's vocabulary effect.
- Theorem 3's claim about the sign of residuals from an extrapolated 1D fit (line 113) does not follow from Δ_ot<0 alone. The fit absorbs part of the effect.

**C9. The M_asym headline is selected after seeing results (Table 4, lines 248–251).**
- "Unified c=0 (Huber)" is the one cell with the largest tiny-width gain.
- Under Linear loss, c=0 makes tiny RMSE worse (−10.2%), while other counts improve 20–25%.
- `M_base`, the "tiny"/"large" split, and "Linear" versus "L2" are never defined. The caption speaks of `M_quad` while the columns say `M_base`.
- The 86–92% "excess removed" is in-sample on the sweep that defines the envelope. The non-circular figure is 37–50%, and the rest is attributed to bs=28–32 being outside the fitted grid. The title and abstract item (4) should lead with the non-circular number.

**C10. The Chinchilla "short-run contamination" claim hides what the data is.**
- `AGENTS.md` records that `colpret_chinchilla.csv.gz` is a reconstruction of Hoffmann Fig. 4 with tokens = FLOPs/(6N), not training logs. The paper (lines 155–156, Table 1) calls them "short runs" and never discloses this.
- A 6.7× RMSE drop from deleting the 11 worst points (n=245→234) is largely mechanical. The two RMSEs are on different datasets.

## (3) MAJOR issues

- **M1. Model comparison.** There is no `M_{A_V}(c free)` versus `M_{A_V}(c=0)` test. That is the controlling comparison for "c=0". `M_{A_V}` has 7 free parameters against 6 for `M_1`. I back-solved this from the BIC values, and the parameter counts are not stated in the paper. `M_1`'s LOWO RMSE is 0.0301 for both cool and const (lines 195 and 197), which looks suspicious.
- **M2. "Preregistration" has no external timestamp.** Experiments 24–28 are all dated 25Dec2026. Four preregistered experiments failed gates (14, 19, 20, 23) and the estimators were replaced afterwards. That is forking paths, not preregistration. The ledger is also inconsistent: Experiment 17's multiplicative-noise rejection rate is 0.115 there, against 0.145 in Experiment 26.
- **M3. Scale.** The controlled evidence spans 1–113M parameters on one architecture family. The broad conclusion needs the 0.5–7B regime, where the dark-matter debate sits.
- **M4. Theorem 1 regime.** It holds only if the truth is a one-term law in N0. The converse (a true second term absorbed by `c>0`) is not analyzed. The δ pinned at the bound 4.0 (lines 76 and 174) is far from the theory's predicted δ=η≈0.67. The LRT rejections therefore need not come from the Theorem 1 mechanism.
- **M5. Fragile or sloppy statistics.**
  - The Table 1 comparisons rest on 7-point holdouts.
  - The "variance-preserving James-Stein" formula at line 219 leaves `s_w`, `m_w` and `ỹ` undefined, and it is not the standard JS estimator.
  - The simulation-size estimates (600 ladders each) carry standard errors of about ±0.009.
- **M6. Practical guideline 1 is weak.** A per-vocabulary `A_V` has no predictive law across vocabularies.
- **M7. Related work.** It is one paragraph. It omits the hyperparameter-scaling and scaling-under-schedule literature.

## (4) MINOR items

- **Anonymity leak.** `Theorems.lean` line 3 names `brando90/dark-matter`. That would deanonymize the supplement.
- **Wording.** Remove "SymPy-verified = machine-verified": it is symbolic computation, not formal proof. Replace "provably" (lines 40 and 94) and "strictly" where only first-order asymptotics hold.
- **Convergence condition.** The `y<1` condition at line 86 is not a correct series-convergence criterion for `x = y(1+x)^η`.
- **Lean comment mismatch.** Lines 31–32 say "exponent k ≥ 1" while the hypothesis is `0<k` (line 35).
- **Notation.** `B`/`G` and `δ`/`β` are used inconsistently across the abstract, Eq. (`joint2`) and Eq. (`asym`).
- **Density.** The abstract is about 400 words. Numbers are quoted to 4 digits throughout, and the tables are `\scriptsize` plus `\resizebox`. Cut to the 5–6 numbers that matter.
- **Anchoring.** Define "tiny" and "large" widths and the "fixed-recipe" reference recipe, and cite them in the Table 4 caption.
- **Unrelated appendix.** Appendix B (RL) is unrelated to the main claim.
- **Mixed names.** Line 54 mixes "Exp" and "Experiment" names. The paper should be self-contained, with no repo-only experiment references.

**TLDR-end:** [dark-matter: ICML 2027 area-chair review] Score 4/10, Borderline leaning Reject (no Oral or Award). Top problems: the Lean file covers only integer-exponent monotonicity (two lemmas assume their conclusion), the c_eff growth contradicts the predicted rate, the null tests are powerless and sensitive to c, and the paper may not use the official ICML style. I edited no files; I did run `lean Theorems.lean` (exit 0).
