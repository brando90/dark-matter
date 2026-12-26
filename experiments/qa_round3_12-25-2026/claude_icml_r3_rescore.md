# Round 3 AC re-review: 5.5/10, Borderline

This rests only on the four pasted files. I did not open `summary.json` or the scripts, re-run anything, or compile the PDF. The pasted source has no line numbers, so I cite by section and quoted phrase. I re-checked the arithmetic I quote.

## 1. Score and decision

| Round | Score | Decision |
|---|---|---|
| 1 | 4 | Reject |
| 2 | 5 | Borderline (weak reject to low poster) |
| **3** | **5.5** | **Borderline: a strict reviewer gives 5, a sympathetic one 6** |

Round 3 answers the right questions (equivalence instead of failure-to-reject, same-hardware control, second architecture), but each answer is thin or conditional. The abstract also got worse.

## 2. What Round 3 genuinely fixed

- **Hardware confound removed (Exp 31A).** All 3 same-GPU pairs shift negative (−0.7671, −0.8400, −0.9346 nats), more than 10× the 0.063 seed SD. The MAE figures check out: 0.2381 vs 0.8472, a 3.56× reduction.
- **The prediction is now truly out-of-sample.** The (G, γ) values come from E5, which shares no runs with Exp 31. I confirmed −0.6474 and −0.5327 follow from G=0.4253, γ=0.3844 if D is in units of 10⁹ tokens.
- **Equivalence bounds exist (Exp 30A).** The 95% upper limits are 0.0328 (Porian `rw`), 0.0459 (`owt2`) and 0.0343 (each E5 arm). The uninformative ones are disclosed: 0.2061 (Chinchilla) and 0.3873/0.4325 (Exp 29).
- **Confidence intervals on c (Exp 30B).** The E5 interval moves from [0.025, 0.060] under M_1 to [0.000, 0.020] under M_AV. Exp 29 gives [0.000, 0.025] and [0.000, 0.035].
- **Round-2 text items.**
  - Theorem 1 now separates the global inequality from the y ≪ 1 expansion.
  - The −0.3773 vs −0.996 discrepancy is reconciled.
  - The 3.13× gradient is used for Phase 1.
  - "Slightly preferred" replaces "beats" for ΔBIC = 0.97.
  - The 0/20 power result and the SD = 0.005 gate are disclosed.
  - The leaked markdown bold is gone and the style file is applied.

## 3. Remaining flaws

### CRITICAL

1. **The equivalence bounds are tight only where the paper's own confound applies (§6 and abstract's last sentence).**
   - Theorem 3 says E5's small widths are depressed by −0.06 to −0.38 nats. A positive fast term of that size would be cancelled, so a 0.034 bound on E5 does not bound it.
   - The only deconfounded design (Exp 29) gives 0.39–0.43 nats, which bounds nothing.
   - §5 reports +0.23 to +0.53 nats of tiny-width excess on Porian `rw`, while §6 bounds the fast term at 0.0328 on "Porian `rw`". State which subset each uses, or this reads as a contradiction.

2. **The bounds are conditional on a band that looks post hoc, and "formal equivalence" overstates them.**
   - Without the anchor, `owt2` is 0.0746 and fails the 0.05 margin. The abstract's "0.0328–0.0459" depends on it.
   - The anchor α ≥ 0.7·α̂₁ takes α̂₁ from the one-term fit. If a fast term exists, α̂₁ is biased upward, so the constraint favours the null.
   - δ ≥ 0.40 leaves any second term with β < α + 0.4 unbounded.
   - Four of seven point estimates sit exactly at the B = 0 boundary, where percentile bootstraps are known to be unreliable. The gate tests only one planted value (+0.08), at SD 0.015, while E5's real SD is 0.0377.
   - The gate never plants an effect at the margin itself, and its pass threshold of 34/40 is 85% coverage for a 95% bound.
   - Neither Exp 30 nor the manuscript says the 0.05 margin was fixed in advance.

3. **Exp 31A is still not the causal test that the Fig. 4b caption claims.**
   - It has 6 runs, one seed per cell, two widths, untied only and constant LR only.
   - The "zero-shift rival" is a strawman: no model predicts that 3× the tokens leaves loss unchanged. I asked for a rival that predicts a different magnitude.
   - Theorem 3 under-predicts all three pairs (by 16%, 23% and 43%). It also gets the width trend backwards on `bpe8k`: predicted magnitude falls from 0.647 to 0.533, observed rises from 0.767 to 0.935.
   - Steps still co-vary with D, as the text admits. D of 21M–104M tokens is below E5's minimum of about 150M, so the fit is extrapolated.
   - At about 366 steps and roughly 6 nats, these models are barely trained, so a clean D-power law is not expected.
   - The abstract and the Fig. 4b caption still headline the historical-control result as a "causal test" with "ρ = +1.000 on 4/4 arms". That is the Round-2 critical flaw, unedited.

### MAJOR

4. **Abstract claim (2) is still presented as an independent mechanism.** The ΔBIC of +28 to +33 and the CI collapse come from E5, the confounded design. On matched D/N, M_AV loses (−95.59 vs −98.04) and its ĉ is higher than M_1's (0.015 vs 0.010). The §4 body admits "inconclusive"; the abstract does not.
5. **"Beats M_AV(c free) by ΔBIC +3.01 to +3.47" is the penalty.** ln(40) = 3.69, so the fit improves by only 0.2–0.7. This is the coin-flip issue from Round 2, now in the abstract.
6. **The MoE result (Exp 31B) is underpowered and oversold.**
   - Untying effects of +0.0017, −0.0131 and +0.0220 are single-seed differences against a seed SD of 0.045–0.063. "Hurting on 2/3 widths" is noise.
   - The 6.34× and 6.68× ratios compare against c = 1 only. The live alternative, c ≈ 0.04, is untested.
   - This is an FFN swap in the same backbone at 1.05M–4.31M parameters. "Two architecture families (1.05M–113.5M)" in the abstract overstates both breadth and range.
7. **The c intervals are weaker than the wording suggests.**
   - "Exact" bootstraps appear to sit on a 0.005 grid.
   - With B = 200, each 2.5% tail has 5 resamples.
   - `cool@20` and `const@20` are the same runs, not a replication.
   - Exp 29's [0, 0.035] cannot exclude the c ≈ 0.025–0.035 that E5's M_1 reported.
8. **Non-rejection at c = 0 depends on the E ≥ 1.0 floor (§6).** At E ≥ 0 the p-values are 0.085 and 0.095, `rw` rejects at c = 0.0166, and the pooled 120-point test rejects at p = 0.0033. The paper discloses this, but the abstract's "fails to reject everywhere" does not reflect it.
9. **Theorem 2's quantitative check fails (§3).** It predicts a slope of −0.077 and 30× growth; the data show −0.303 and 4–5×. It assumes a shared E while the fits free E_V. The circularity from Round 2 (assuming A_V1 > A_V2) remains.
10. **Round-2 items still open.**
    - The paired-shift gate was not re-run at the real SD of 0.063.
    - The untying effects (−0.0119, +0.0028) still have no CI.
    - "4/4 arms" is still reported where the code evaluates 8 combinations.

### MINOR

- The abstract is longer and denser than in Round 2. Cut it to about three claims and five numbers.
- The intro says "29 analyses total"; the ledger has 31. The contribution list omits Exp 29–31.
- The E5 arms have identical 95% limits (0.0343) despite different α̂₁ and 90% limits. Check for a grid or seed artifact.
- "TOST" is a misnomer for a one-sided bound. "Randomized" in the paper is "pseudorandomized" in RESULTS.
- State the units of D for (G, γ), or the Theorem 3 numbers cannot be reproduced.
- H31-A cannot fail as specified (sign plus beating zero).
- `hyperref` is loaded before `icml2026`, which risks an option clash. Check the 8-page limit and the 2027 style when it is released.

## 4. Verdict

- **Acceptance odds:** about 25–35% as written. With the abstract rewritten and criticals 1–3 reframed honestly (no new experiments), about 40%.
- **Oral:** under 2%.
- **Award:** effectively zero. The theorems are reparametrization algebra, the thesis is a conditional null at up to 113M parameters, and Porian and Pearce already own the embedding and schedule story.

**For Strong Accept:**
- A matched-D/N ladder with at least 5 seeds, at least 8 widths and at least 2,000 steps at the smallest width, so the deconfounded bound is tight (under 0.05 nats).
- A dual-D design that separates steps from tokens and is tested against a pre-registered quantitative rival.
- Equivalence by test inversion with a pre-registered margin and no null-derived anchor.
- Abstract claim (2) either replicated under matched D/N or demoted.

**For Award contention, additionally:**
- The same result at 0.5B–7B parameters.
- A genuinely different architecture.
- A prospective prediction that a rival theory gets wrong.
