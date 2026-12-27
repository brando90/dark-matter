Warning: this sign-in ends between 2027-01-03 and 2027-01-06 (in 7 days at the earliest). Renewing it does not move those dates. Run claude auth login before then, or use claude setup-token for unattended jobs.
# Round 4 AC re-review: 5.5/10, Borderline (unchanged)

This rests only on the four pasted files. I did not open `summary.json` or the scripts, re-run anything, or compile the PDF. I re-checked the arithmetic I quote, and reconstructions I computed myself are marked as mine.

## 1. Score and decision

| Round | Score | Decision |
|---|---|---|
| 1 | 4 | Reject |
| 2 | 5 | Borderline (weak reject to low poster) |
| 3 | 5.5 | Borderline |
| **4** | **5.5** | **Borderline: evidence improved, manuscript did not follow it** |

Round 4 ran the right experiments, and they came back partly adverse. The body reports them in single sentences, but the abstract, Fig. 4b caption and practitioner guidelines still state the pre-Round-4 story. With text-only fixes this is a 6 to 6.5.

## 2. What Round 4 genuinely fixed

- **The null-derived anchor is gone (Exp 32A).** Unanchored bounds are 0.04–0.07 nats on Porian `rw` and `owt2` across δ ∈ [0.35, 1.00], against 0.0328/0.0459 anchored. The gate now plants at the margin itself: 2/30 Type-I at both SD = 0.015 and the real E5 SD of 0.0377.
- **The absorption diagnostic is an honest disclosure.** A free one-term fit absorbs 93.93% of a +0.05-nat fast term on 10 widths and 83.80% on the 65-point surface.
- **The §5-vs-§6 contradiction is resolved.** The tuned subset is now stated as disjoint from the 566-run sweep, and the E5 bound carries the Theorem 3 caveat.
- **The c intervals are continuous with B = 1,000 (Exp 32B).** E5 `cool@20` moves from [0.0197, 0.0593] under M_1 to [0.0000, 0.0234] under M_AV.
- **Exp 33A is a real factorial, and its arithmetic checks.**
  - The token effect is −0.0832, the step effect −0.3607, the interaction −0.0975 and the total −0.4438.
  - It shows that the shifts previously credited to Theorem 3 are mostly not token effects. That is the most informative result in the paper, and it cuts against claim (3).
- **Exp 33B is a real non-attention test, and its arithmetic checks.**
  - The ratios are 4.86×, 7.36× and 0.66×, and the mean untying effect is −0.0437.
  - c = 1 failing is the robust finding.
  - c = 0.04 beating c = 0 is probably real: the effect has the same sign on 4/4 widths and decays smoothly (−0.058, −0.048, −0.038, −0.030).
  - It uses a single vocabulary, so the paper's A_V explanation cannot absorb it.
- **Text items.** The MoE result is now "within single-seed noise" with c ≈ 0.04 "not discriminated". ln 40 is disclosed, "8/8 arm-schedule pairs" is stated, `hyperref` loads after the style, and the analysis count is consistent at 33.

## 3. Remaining flaws

### CRITICAL

1. **Abstract claim (3) is contradicted by Exp 33A, and the abstract omits 33A.**
   - The abstract still says the dual-D runs "reproduce Theorem 3's negative shift on 20/20 and 3/3 cells". Fig. 4b still says "matches Theorem 3's zero-shot prediction".
   - The paper's own factorial attributes 81.3% of such shifts to steps.
   - E5's (G, γ) was fitted where steps and tokens co-vary, so G·D^−γ is a training-duration term. Relabel the mechanism as a training-horizon confound.

2. **The 18.7%/81.3% split is not estimated to that precision, and "pure step" is not pure.**
   - Cell `d36_s1024` has SD 0.2747, so its two seeds differ by about 0.39 nats. By my calculation the token main effect is −0.083 ± 0.098 (SE), which is indistinguishable from zero.
   - The clean contrasts are token −0.132 ± 0.007 at S = 3072 and step −0.312 ± 0.018 at D = 12, roughly 30/70.
   - Steps vary only through batch size (8 to 72) and LR (3× range, untuned). An LR of 0.0199 likely explains the unstable cell.
   - It is one width at 6.4–6.8 nats. It says nothing about N-dependence, so "reinforces … not dark-matter terms in N" is a non sequitur.

3. **All three "preregistered rivals" lose to predicting no change.**
   - Zero-shift MAE is 0.263 by my calculation, against 0.3007, 0.3237 and 0.5087. The rival comparison is uninformative; only the factorial is.
   - Using the manuscript's (G, γ), I get a Theorem 3 prediction of −0.788 for the same-batch diagonal against −0.444 observed. That is a 77% over-prediction, where Exp 31A under-predicted by 16–43%.
   - So "explaining why … shifts exceed Theorem 3 predictions" fails on 33A's own like-for-like cell.
   - I get 0.470 for the token-law MAE, not 0.5087. State the rival definitions.

4. **Guideline (1) and the c = 0 thesis are contradicted by Exp 33B.**
   - "Count N_nonemb (c = 0)" is stated unconditionally, and the abstract says c > 0 "manufactures" a fake term.
   - Only three c values were tested, so ĉ could be well above 0.04. What generalises is "c = 1 is wrong", not "c ≈ 0".
   - The fit has one seed, 4 widths and 0.8 decades of N at 5.6–6.4 nats. The architecture is unspecified, and N_nonemb grows irregularly with width.

### MAJOR

5. **"Exact … Neyman–Pearson" is an overclaim.** These are bootstrap inversions with B = 250 on a 0.01 grid.
   - A 2/30 gate is compatible with true size from about 1% to 22%.
   - `owt2` fails the 0.05 margin at δ ≥ 0.50, and `rw` only ties it.
   - The gate does not say whether Type-I error was checked on the 65-point wild-cluster design that the headline bounds come from.
6. **The 0.01 bounds sit at the grid floor.**
   - Chinchilla jumps from > 0.50 at δ = 0.35 to 0.01 at δ = 0.50. That cliff needs an explanation.
   - Report the unconstrained sign of B. If the data want B < 0, this is the E5 artifact again.
   - The headline Chinchilla bound comes from a figure reconstruction, cleaned post hoc, with unknown counting convention.
7. **No ladder in the paper controls steps.** At fixed batch size, matched D/N makes steps proportional to N. By 33A's own logic, the "deconfounded" Exp 29 is step-confounded.
8. **The only deconfounded own-data bound is still > 0.50 nats.** The 5-seed, 8-width ladder was not run. All tight bounds rest on third-party data.
9. **The CI collapse is still specific to E5.** On Exp 29, ĉ rises under M_AV (0.0140 vs 0.0108), and [0, 0.0427] contains 0.0385.
10. **Items still open from earlier rounds.**
    - Theorem 2's quantitative check still fails (30× predicted, 4–5× observed).
    - The paired-shift gate still runs at SD 0.005, not 0.063.
    - Untying effects still have no CIs.
    - "Preregistered" has no timestamp evidence; Exp 32 and 33 share one date with their results.

### MINOR

- The abstract is longer again, at roughly 50 numbers. Cut to three claims.
- "SSM" is a misnomer for a gated causal-conv net. Drop "genuinely".
- The intro and Table 2 caption still say "beats" for the ΔBIC ≈ 3 penalty gap.
- Ledger row 30 still lists the superseded anchored bound, and still calls it "TOST".
- The `0.01*` in Table 4 has no footnote.
- M_1 ĉ is 0.0385 in Table 2 and 0.0368 in Exp 32B.
- The contribution list omits Exps 29–33.
- "Zero-shot" in Fig. 4b uses (G, γ) fitted on E5 itself.

## 4. Verdict

- **Acceptance:** about 30–35% as written. About 45–50% if criticals 1–4 are fixed by rewriting.
- **Oral:** under 2%.
- **Award:** effectively zero. The thesis is a conditional null below 114M parameters, and the strongest new results weaken two of the four headline mechanisms.

**Highest-value next steps:**
- Reframe the paper around what survived: c = 1 fails on three architectures, fast terms are at most 0.07 nats on tuned surfaces, and the small-scale shifts are training-horizon effects.
- Rerun the 2×2 with at least 5 seeds, tuned LR per cell and at least 3 widths.
- Add a data-repetition arm (fixed steps and batch, varying unique tokens). That is the clean separation of tokens from steps.
- Profile c continuously on the conv model with at least 3 seeds.
