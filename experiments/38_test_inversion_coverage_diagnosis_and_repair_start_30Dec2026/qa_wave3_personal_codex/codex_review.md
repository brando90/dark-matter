**TLDR-end:** [dark-matter: Wave 2+3 Light QA] **FAIL — 1 critical, 11 major, and 11 minor findings.** The strongest controlled experimental results survive inspection, but the preregistration claims, statistical inference, and interpretation of Experiment 38 require corrections before submission.

## Verification performed

**Light QA — 1 model, 1 stage, read-only.** Reviewed `91900f3..eacf828` on 12-30-2026.

| Check | Result |
|---|---|
| Frozen preregistrations at `18b935f`, `88e97f1`, `78efc4b` | All three match HEAD byte-for-byte |
| Experiment 36 and 38 pytest suites | 6/6 passed |
| Experiment 37 audit verification | 153/153 evaluations, 44/44 source hashes, 3/3 mutation tests passed |
| Independent reconstruction of Experiment 37 inputs | All three datasets match saved arrays |
| Paper number verifier | 132/132 tokens matched, with material limitations below |
| Rendered ICML paper | 11 pages total, main body and disclosures finish on page 8 |
| Technical report | 39 pages, 18 experiment fragments |
| Anonymization and fonts | No identifying content detected in the submission PDF, all checked fonts embedded |
| `git diff --check` | Passed |

I independently recalculated selected statistical tests from the saved observations and tested verifier weaknesses using in-memory mutations. I did not retrain models, regenerate the complete simulations, rebuild PDFs, modify files, launch background jobs, use subagents, send email, or perform Git writes.

### File references

The following abbreviations identify the exact paths used below.

| Reference | Path |
|---|---|
| E36 | `experiments/36_prospective_1p9b_extrapolation_matched_arch_and_shared_ckpt_start_29Dec2026/` |
| E37 | `experiments/37_full_grid_inversion_audit_start_30Dec2026/` |
| E38 | `experiments/38_test_inversion_coverage_diagnosis_and_repair_start_30Dec2026/` |
| Paper | `latex/icml2027_dark_matter/00_main_icml2027.tex` |
| R36 | `latex/results/36_prospective_billion_extrapolation_matched_arch_shared_ckpt.tex` |
| R37 | `latex/results/37_full_grid_inversion_audit.tex` |
| R38 | `latex/results/38_test_inversion_coverage_diagnosis_and_repair.tex` |
| Assessment | `docs/PROJECT_STATE_AND_ICML2027_ASSESSMENT_12-30-2026.md` |

## CRITICAL

### C1. The claimed untouched StripedHyena outcomes contradict prior repository history

**Locations:** E36 `PREREG.md:3–6,34–37,79–86`, `results.md:3–5,24`, Paper `165–168`, Assessment `24–28,39`.

Experiment 36 explicitly claims that the StripedHyena outcome columns had never been inspected or fitted in this project before preregistration.

Commit `7e44cdc`, dated October 21, 2026, already contains the following evidence.

- `experiments/dm5_small_to_large/dm5_data.py:46–64` loads and analyzes StripedHyena losses.
- `experiments/dm5_small_to_large/RESULTS_dm5.md:30,40–42` reports the earlier extrapolation analysis.
- `experiments/dm5_small_to_large/results/ladders.csv:105–106` includes the 0.76B and 1.16B models subsequently described as genuinely unseen.

I matched all **26/26 final observations**, including all eight current holdouts, against the earlier unified dataset by model name, parameter count, tokens and loss.

The earlier experiment used a different endpoint definition, taking median training loss near \(D=20N\). I found no evidence that those earlier fits used the identical final observations now evaluated. Nevertheless, the claim of previously untouched outcome columns is false.

**Minimal fix:** Preserve the historical preregistration unchanged. Add a dated correction and replace the manuscript claim with “We prospectively specified a new final-checkpoint extrapolation split on previously available and partially analyzed StripedHyena training curves.” Disclose the earlier analysis in the submission explanation. Distinguish the `loss` field from independently established validation loss.

## MAJOR

### M1. Experiment 36B substitutes a different primary Porian hypothesis

**Locations:** E36 `PREREG.md:38–40,70–71`, `run_exp36_part_a_b.py:597–643,670–695,718–725`, `out/summary.json:442–521`, `results.md:50–51`, Paper `158,168,290`, R36 `21–22`.

The frozen H36B-3 specifies 359 sweep training runs, disjoint tuned test widths **640 and 832**, Huber-fitted comparators and an exact paired test.

The implementation instead:

- Evaluates eight tuned widths from 576 through 1504.
- Uses ordinary squared-error `fit_m_base` baselines against a Huber-fitted asymmetric model.
- Computes a separate test on 207 sweep observations.
- Substitutes the 74-point Porian 2D accounting comparison into the primary four-test Holm family.

Consequently, the reported Holm values do not describe the frozen family. The two-observation exact two-sided test originally specified cannot attain \(p<0.5\).

**Minimal fix:** Restore the two-width, common-Huber comparison and its paired test. Recalculate the original four-test Holm correction. Retain the eight-width and 2D analyses as explicitly exploratory additions. Report the actual-hyperparameter RMSE of 0.2181 alongside the optimized-envelope 0.1388.

### M2. Porian inference treats interpolated checkpoints as independent runs

**Locations:** E36 `run_exp36_part_a_b.py:645–671,689–695`, `results.md:24,50`, Paper `158,168`, R36 `21`, Assessment `29`. The upstream loader is `experiments/26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026/part_b_crosscorpus.py:34–53`.

The 74 test observations are interpolated budget points from **18 training trajectories across nine widths**. The runner flips their paired squared-error differences independently.

Independent recalculation gives:

| Sign-flip unit | Units | Unadjusted p |
|---|---:|---:|
| Individual interpolated observations, current Monte Carlo implementation | 74 | 0.000005 |
| Corpus × width trajectories | 18 | 0.00000763 |
| Width, retaining both corpora together | 9 | 0.00390625 |

All nine width groups favor body-only counting. The substantive direction survives, although the published significance is exaggerated.

**Minimal fix:** Aggregate squared-error differences by trajectory, report the nine-width sensitivity, and replace “74 runs” with “74 budget observations from 18 trajectories at nine widths.” Remove the current \(p_{\rm Holm}=2\times10^{-5}\) from the primary claims.

### M3. The sharp parameter-counting regime boundary is unsupported

**Locations:** E36 `run_exp36_part_a_b.py:604–606,622–628,652–657`, `results.md:24,50,93`, Paper `84,158,168,356`, R36 `9,21,32`, Assessment `15,18,29`.

The Porian training grid actually begins at **331,776 body parameters**, with 9,682,944 embedding parameters under the untied convention. This contradicts the asserted \(N_0\ge2\) million characterization and supplies another sub-million-body, embedding-dominated anchor.

The 2D calculation uses \(N_0+2Vw\), reaching **977,575,936** parameters. The quoted approximately 901M corresponds to \(N_0+Vw\), used in the separate sweep comparison.

Additionally, the observed Porian two-term \(c=1\) RMSE is **0.0520**, better than both one-term errors, 0.1176 and 0.1855. The real observations cannot establish that this improvement is exclusively an embedding artifact or that real-data rejections are false positives.

**Minimal fix:** Report both parameter conventions and their actual ranges. Replace “sharp regime boundary” with a conditional observation about the tested splits. Include 0.0520 in the paper's two-term column and describe the proposed explanation as a hypothesis.

### M4. E5's implemented split and denominator differ from preregistration

**Locations:** E36 `PREREG.md:39,95`, `run_exp36_part_a_b.py:541–594`, `out/summary.json:413–439`, `results.md:24,52`, Paper `168`.

The 1D implementation uses 30 Phase-1 cells across six arms, versus the specified 20 cells across four arms. It omits the specified 1D two-term comparator.

The joint calculation requests `cool@35`, which is absent from the input. It actually evaluates `cool@10` and `cool@20`, yielding **60 → 20** cells despite the output key claiming **90 → 30**.

The reported \(p=4.0054\times10^{-5}\) independently flips 20 correlated checkpoints. Grouping them by the ten held-out models gives \(p=0.0078125\), while grouping by their five widths gives \(p=0.125\).

**Minimal fix:** Assert the expected arms, budgets and sample sizes before fitting. Restore the registered 1D analysis and two-term comparator. Rename the existing joint output to reflect its actual design, disclose the deviation and use model- or width-blocked inference.

### M5. Experiment 36C-2's primary paired test groups the wrong observations

**Locations:** E36 `run_exp36_analysis.py:407–411,488–507,531–542,573–579`, `train_exp36_gpu.py:455–465`, `out/summary.json:1073–1094`, `results.md:16,84–85`, Paper `205`, R36 `32`, Assessment `29`.

The data are sorted by depth, tying mode and seed. The code then averages adjacent pairs, which mixes seeds instead of pairing tied and untied observations by seed.

My recalculation from the 84 saved runs gives:

| Grouping | Exact pooled p |
|---|---:|
| Current adjacent rows | 0.4453125 |
| Intended 12 architecture × depth × seed blocks | 0.3115234375 |
| Six depth × seed blocks sharing token streams across all four arms | 0.2500000 |

The convolutional architecture's separate \(p=0.000488\) also becomes **0.03125** when tied and untied observations sharing a stream remain together.

**Minimal fix:** Construct a keyed dataframe of squared-error differences, group explicitly by the intended identifiers, assert expected membership and add a row-permutation invariance test. Report the six-stream sensitivity and recompute Holm. The pooled null conclusion remains unchanged.

### M6. Additional preregistered analyses and execution details are incomplete

**Locations:** E36 `PREREG.md:18,27–28,35–36,43,53–55,95`, `run_exp36_part_a_b.py:139–185,370–395,488–507`, `train_exp36_gpu.py:346–348,379–381`, `results.md:3,13–14,91,97`, Paper `205,383`.

- The registered simulation seed is `20261229`. The actual simulation streams begin at `20263600` and `20263800`.
- OpenLM's \(E_{\min}=0\) sensitivity is missing.
- StripedHyena's \(E_{\min}=0\) sensitivity covers the LRT but omits inversion and forecasting.
- The registered excess-exponent sensitivity grid is absent from the new public-ladder analysis.
- The hardware change is disclosed, but the software and token pool also changed from PyTorch 2.7 and 126.7M tokens to PyTorch 2.16 and 983,083,281 tokens.
- The 120-step cooldown ends at peak LR divided by 120, whereas the frozen short-arm description states that it reaches zero.

**Minimal fix:** Add a planned-versus-executed deviation table. Mark the omitted sensitivities incomplete or perform them as dated follow-up analyses. Preserve the original plans and qualify claims of exact execution.

### M7. Pointwise margin acceptance is repeatedly described as calibrated upper-bound coverage

**Locations:** E36 `run_exp36_part_a_b.py:150–160,183–190`, `results.md:13,23,92`, E38 `run_exp38.py:390–422,433–446`, Paper `52,72,314–317,326,361`, R36 `17,31`, R37 `15–16`, Assessment `32`.

The simulations evaluate rejection at the true margin and calculate \(1-\widehat P(\mathrm{reject})\). That measures pointwise inclusion of the true margin. The simulations do not construct the complete inversion grid and evaluate the reported binary-search upper endpoint on every replicate.

Experiment 37 verifies three selected real grids numerically. Experiment 38 subsequently demonstrates that monotonicity can fail.

The null LRT results of 13/200 and 6/200 pass the registered tolerance of 17/200. This establishes success against that gate, without establishing exact nominal 5% size.

**Minimal fix:** Use “pointwise true-margin acceptance” throughout. Reserve upper-bound coverage claims for simulation results that actually construct and score the upper endpoint. State the numerical gate and observed rejection rates explicitly.

### M8. Experiment 38 overstates causal identification of the undercoverage mechanism

**Locations:** E38 `run_exp38.py:313–345,643–671`, `results.md:22–33,54–61`, Paper `316,361,412`, R38 `3,9,24`, `README.md:30`, Assessment `15–16,32`.

The four procedures form a sequential comparison. Switching from Arm 1 to Arm 2 changes both the residual source across all widths and the degrees-of-freedom inflation. Bootstrap random streams also differ by arm.

The Wilcoxon result establishes smaller minimum-width residuals in **177/220 selected active replicates**. It cannot isolate the causal share of undercoverage attributable to that width.

Furthermore:

- Optimizer matching worsening the observed point estimates cannot establish that optimizer asymmetry explains exactly 0%.
- In the Porian generating process, the largest empirical noise scale occurs at width 160, approximately 0.03564, versus 0.02600 at width 96.
- Both observed grid reversals cross the rejection boundary by just one bootstrap exceedance, from \(12/251\) to \(13/251\).

**Minimal fix:** Replace “proves,” “causally resolves,” “explains 0%,” and “fundamental Neyman–Pearson trade-off” with observed associations under the tested procedures. A causal decomposition would require controlled ablations holding the residual scaling and bootstrap draws fixed.

### M9. Experiment 38's power, coverage and real-surface comparisons are conflated

**Locations:** E38 `PREREG.md:35–47`, `run_exp38.py:524–540,636–640`, `out/summary.json:349–382,389–482`, `results.md:29–33,50–59`, Paper `316–317,326–339,361,412`, R38 `9,15–19`, Assessment `16,32`.

The supported quantities are:

| Measurement | Actual result |
|---|---:|
| Porian \(G=16\), true margin 0.05, pointwise acceptance | 192/200 = 96.0% |
| DGP-35 \(G=8\), true margin 0.05, pointwise acceptance | 180/200 = 90.0% |
| **Porian** power against margin 0.15 | 144/200 = 72.0% |
| Paired false rejections across two simulation cells | 43/400 → 25/400 |
| McNemar discordances | 20 versus 2 |
| H38-2 joint validation gate | **Failed** |

The 95% exact binomial interval for 192/200 is approximately **92.27%–98.26%**. The experiment cannot establish exact nominal coverage or validate the empirical OWT2 bound. Paper line 412 incorrectly associates 72% power with the eight-cluster design.

OpenLM also changes from separate five-scale fits to a pooled 15 corpus-by-width cluster fit. Chinchilla changes from reported counts and independent resampling to reconstructed body counts and 43 clusters. These comparisons cannot isolate the effect of Webb weights.

**Minimal fix:** Label every percentage with its generating process, margin and denominator. Mark the OpenLM clustering deviation and Chinchilla design change. Include the complete four-arm table, including the omitted 0.10-power row, in the report and anonymous supplementary material.

### M10. Experiment 38 saves censored bootstrap p-values as exact p-values

**Locations:** E38 `PREREG.md:18`, `run_exp38.py:272–294,331–345`, `test_exp38.py:49–57`, `out/dgp35_reps.jsonl:116`.

Early stopping breaks after ten exceedances but calculates the numerator against all 199 scheduled draws. This produces an artificial concentration at \(11/200=0.055\).

I found **1,349/4,800** simulated arm results at 0.055. For saved DGP-35 replicate 117, margin 0.44, Arm 0, replaying the complete bootstrap with the same seed gives **0.470**, versus the stored **0.055**.

The binary decision is preserved. The archived p-value is unreliable.

There is also an off-by-one error in the preregistration's explanatory text. With strict \(p<0.05\) and \(B=199\), rejection requires at most **eight** exceedances.

**Minimal fix:** Disable early stopping when saving exact p-values, or store `p_val=null`, the lower bound, completed draw count and stopping flag. Retain the current decision comparison. Document the threshold correction without rewriting the frozen plan.

### M11. Resume and verification logic can certify invalid results

**Locations:** E38 `run_exp38.py:582–616,650–656,718–735`, `test_exp38.py:14–29,60–98`, `latex/icml2027_dark_matter/verify_paper_numbers.py:1,61–69,162–212`.

Three concrete failures:

1. **Unsafe resume.** Existing replicate records are trusted by ID without validating uniqueness, range, configuration, input hashes or originating implementation. The preregistration comparison checks the current HEAD against itself.
2. **Vacuous completeness test.** I removed both `real_surfaces_restricted_webb_wc` and `h38_2_calibration_gate` contents in memory. The completeness test still passed.
3. **Unbound numeric verification.** I swapped 0.1239 and 0.1226 in the manuscript and changed `177/220` to `177/900` in memory. The verifier still reported **132/132 passed**.

The paper verifier also derives Experiment 37's success count from the number of cases instead of the number that passed.

**Minimal fix:** Pin the frozen preregistration hash, record execution revision separately, bind resumable ledgers to input/configuration hashes and require exactly 200 unique IDs per design. Test the six required surface keys, recompute gates and Holm corrections from the ledgers, and verify manuscript numbers against their specific rows, labels and denominators. Add the demonstrated negative mutations.

## MINOR

| ID | Location | Finding and exact minimal fix |
|---|---|---|
| N1 | E36 `run_exp36_analysis.py:72–89,401–402`, `results.md:26`, Paper `205` | The reported seven-width \(t_6\) p-value of 0.125 is the sign-flip result. The paired t-test gives \(t=-1.5451,\ p=0.1733\). Label the tests separately. The width-level CI is correct. |
| N2 | E36 `results.md:26,63–74`, Paper `205`, R36 `9,25`, Assessment `31` | Exact cubic scaling and the 64× span apply to dense only. Convolutional counts span 27,968–1,725,440, or **61.693×**. Report both spans. Specify that 7.37× uses \(c=0.04\) as comparator, while the convolutional \(c=0\) comparison is 4.93×. |
| N3 | E36 `README.md:11–12`, `results.md:14,47–49,95`, Paper `144,155–157,166`, R36 `18–20`, Assessment `3,18,28` | Stale zero-gain wording survives the correction. Hyena improves by 0.0013455 nats. OpenLM Split B differs by approximately 0.0000011. Say “no statistically established benefit,” label the Hyena test as 0.76–1.90B, and remove the bold emphasis on the larger error. Qualify the 1.90B ceiling as applying to the new holdouts because the historical table includes 12B Pythia. |
| N4 | Paper `166`, `latex/icml2027_dark_matter/refs.bib:119–124`, Assessment `28` | *Hyena Hierarchy* establishes the architecture's background but does not adequately identify the evaluated StripedHyena checkpoint release. Cite the actual ColPret/Hitchhiker dataset and distinguish the architecture reference from data provenance. |
| N5 | Paper `313–314`, R36 `15`, E38 `results.md:22` | The Porian control contains **67**, not 65, observations. I reproduced 83.80% absorption on those 67 observations. The E36 correlation is 0.69945815, which rounds to **0.699** at three decimals. E36's acceptance range ends at 89.0%, while 90.0% belongs to E38's fresh baseline. Correct all three labels. |
| N6 | Paper `326–340`, E38 `run_exp38.py:433–446,636–640`, `out/summary.json:247–348` | “The listed tests do not reject” conflicts with the displayed Porian \(p=.020,.015,.005\) entries. The E5 single-arm tests are 1D. Restrict the caption to the relevant primary tests. In E38, remove `coverage_95` and `pass_le_0085` from power records and label the current binomial intervals as one-sided. |
| N7 | E36 `out/part_a_b.json:393`, `out/summary.json:395`, `run_exp36_part_a_b.py:739`, `run_exp36_analysis.py:593` | Both JSON files contain nonstandard `NaN` for a right-censored Hyena bound. Serialize `null`, retain `gt_grid_max=0.5`, and use `allow_nan=False`. |
| N8 | E36 `test_exp36.py:22–40,63–80`, `run_exp36_analysis.py:229–235,308–313`, `train_exp36_gpu.py:338–339,372–393` | The shared-checkpoint test compares copies of the same recorded scalar. It cannot verify restored model and AdamW state. Test restored state tensors directly or store and compare independent state hashes. Compute the budget deviation from raw data and recompute Holm values in the test. |
| N9 | E37 `run_audit.py:100–135`, `verify_audit.py:12–51`, `PREREG.md:26` | The manifest omits imported input loaders, compressed inputs are overwritten during resume, and verification omits the rejection-suffix field. Hash the loaders and arrays, verify the suffix and enforce the declared 30-minute stopping rule. The current saved arrays passed independent reconstruction. |
| N10 | E38 `run_exp38.py:6–8,67–99,221–236`, `test_exp38.py:14–43` | The claimed ill-conditioning fallback checks coefficient signs and finite RSS only. The two normal-equation implementations duplicate logic, `y_norm2` is unused, and the production parity threshold is \(10^{-10}\) despite the stated \(10^{-12}\). Consolidate the solver, add a conditioning check, align tolerances and test the actual `WEBB_6` constant. |
| N11 | `README.md:18–22,30,33,42,125`, Assessment `38–39`, `latex/icml2027_dark_matter/verify_release.py:19–43,53–60`, `Makefile:17–18` | Expand the 01–10 range into individual links for experiments 02–09. Correct `dm5_small_to_large/RESULTS.md` to `RESULTS_dm5.md`. Label 2.5× as pooled error. Reconcile the 420 count with the differing treatment of E35's 40 trunks/120 evaluations and E36's 12 trunks/36 endpoints. References begin on **page 8**, and the log contains **19 underfull warnings**. Run both verifiers from `make verify`, check complete section ordering, include the new identifying commit hashes, and bind PDF verification to current source hashes. |

## Preregistration and submission compliance

The three named preregistration commits precede their corresponding result commits, and their frozen contents remain intact. Local Git history supports that chronology. It cannot independently establish remote push timing or that no earlier outcome access occurred.

**ICML Scientific Rigor 12:** For the question about statistical analyses on newly collected or simulated data, **Yes** is supported. Leave the optional external registration URL blank. The disclosure should distinguish the prospective repository plans, historical exploratory analyses, previously accessed public curves, Experiment 37's known-outcome numerical audit, and the execution deviations above. Assessment line 39 also overstates the availability of ready-to-paste external-registration drafts for Experiments 34–35.

**Page limit and anonymization:** I found no actual page-limit violation or identifying content in the inspected submission PDF. The technical report intentionally contains identifiable repository and machine information and must remain separate from an anonymous submission.

**Experiment 37's central numerical conclusion survives.** The three binary thresholds of 0.06, 0.07 and 0.40 nats agree with their complete-grid rejection boundaries. All 153 margin records are present. Its limited numerical interpretation is appropriate.

## Independent venue assessment

**ICML 2027 — weak reject in its current state. TMLR — credible candidate after substantive corrections. Award — no.** The shared-checkpoint intervention is the strongest contribution, with a reproducible −0.3864-nat repeated-training effect and an additional −0.0221-nat fresh-data effect satisfying the registered equivalence margin. The matched architecture experiments and negative calibration results add meaningful scientific value. However, the prior-outcome disclosure, changed primary hypotheses, incorrect pairing, unsupported regime boundary and causal interpretation of bootstrap behavior materially weaken the submission. The billion-scale public forecasts also provide less independent validation than the assessment implies. I disagree that a short prose pass would make the paper submission-ready. After correcting the inference and narrowing the claims, the work could make a valuable TMLR methodology paper and a competitive ICML diagnostic paper. The existing evidence does not justify award-level expectations or precise subjective acceptance probabilities.

The structural review was completed. Structural changes and all other fixes were skipped under the explicit read-only instruction.

VERDICT: FAIL
CRITICAL_ISSUES: 1
MAJOR_ISSUES: 11
FIXES_APPLIED: 0
STRUCTURAL: SKIP
SUMMARY: The controlled experimental findings retain scientific value, but prior-outcome disclosure, preregistration deviations, incorrect statistical units and unsupported calibration claims prevent release approval. The existing automated checks pass despite demonstrated verification gaps.