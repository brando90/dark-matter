Harness: **Codex CLI**. Model: **gpt-6-astra**. Effort: **ultra**, confirmed in the local launcher command. Reviewer: this independent QA session, not ub9sc. Target: main, **6f910b60140e7ab70bde1347997f3e499796845d**.

What ran: local Python numerical recomputation, independently written NNLS and bootstrap, and source review; no other reviewer agents, network, paid API calls, training, repository modifications, commits or pushes. Python 3.12.3, NumPy 2.2.6, SciPy 1.17.1; single-thread BLAS, up to 32 local CPU workers. These are computed numerical checks, not Lean proofs or differential testing of a formal specification.

What I could not check: original training execution or Slurm states/accounting, uncommitted collection/hash receipts, the author's original Python/library environment, or the original individual 1,000 bootstrap fits, which are not saved in analysis.json. I did not rerun the historical synthetic-control bootstraps. Numerical global searches are evidence for the reported minima, not a mathematical certificate of global optimality. The available Python is 3.12, rather than the repository's prescribed 3.11.

**Result: the NNLS repair fixes the earlier wrong B = 0 conclusion. No HIGH headline-fit or verdict error found.** There are two MEDIUM bootstrap-optimization defects, three MEDIUM prose contradictions, and three LOW precision/stale-text findings below. The independent bootstrap summaries are statistically compatible with the committed summaries, but individual refits and a literal rerun expose optimizer sensitivity. The mechanical labels remain **const: undetermined; cool@20: embedding accounting; combined: undetermined because the schedules disagree**.

Of 112 scalar comparisons, **109 match at four significant digits**; the three exceptions are small optimizer-tolerance/rounding differences listed under L3. All **2,408 profile-grid RSS values** match at four significant digits. This is not an overall “clean” review because of the findings.

**Independent recomputation and comparison.**

I read all 92 phase-1 and 10 phase-2 raw/result.json files, selected the body-default learning rate, excluded the own-BPE 50k tokenizer control, and averaged seeds separately for each width/vocab/tie combination and schedule. The raw data produce 40 points per combined schedule, with vocab groups 8192, 32768 and 50432. Const has 30 three-seed phase-1 points and 10 single-seed phase-2 points; cool@20 has one seed at every point. Both independently loaded vectors and the per-point seed arrays agree with the repository loader.

My linear solver is a separately written, column-normalized Lawson–Hanson active-set NNLS using SVD least-squares solves. It does not call analyze.py's NNLS, enumeration, fitting, loading or bootstrap functions. I checked it against exhaustive support enumeration on 60 independent designs: maximum RSS difference 1.9984e-15. On the repository's 500 random designs, the maximum difference between its solver and mine is 4.2188e-15. The repository's own scipy-versus-enumeration check reproduces 3.8303e-15, supporting the “4e-15” text claim.

For nonlinear optimization I used differential evolution followed by bounded Nelder–Mead, then explicit optimization of the delta = 4 face and additional interior starts where needed. Profile calculations separately optimize the exponents at every c = 0, 0.01, ..., 3, retain the nested M1 candidate, and interpolate crossings of n log(RSS/RSS_min) = 3.841. I retained the analyzer's inherited exponent-search bounds for comparison; the reported M2 optima all reach delta = 4, with alpha well inside its bounds. The code approaches 4 from below, while my closed-bound optimizer can attain it exactly.

The following values are independent computations; extra digits make the precision comparison inspectable. M1 has no delta or B.

| Data / schedule | Model | RSS | c | alpha | delta | B | 95% profile set of c |
|---|---|---:|---:|---:|---:|---:|---|
| Both / const | M1 | 0.02500146124 | 0.03867030 | 0.07530626 | — | — | [0.01975575, 0.06068595] |
| Both / const | M2 | 0.02403705358 | 0.03848990 | 0.07450497 | 4.000000 | 0.03954465 | [0.02139370, 0.05885815] |
| Both / cool@20 | M1 | 0.02335440767 | 0.03851120 | 0.07698487 | — | — | [0.02000268, 0.05996353] |
| Both / cool@20 | M2 | 0.02260627170 | 0.03783420 | 0.07622016 | 4.000000 | 0.03475454 | [0.02100090, 0.05774801] |
| Phase 1 / const | M1 | 0.009533180502 | 0.01659388 | 0.16286466 | — | — | [0.004844852, 0.03055192] |
| Phase 1 / const | M2 | 0.007501578789 | 0.01566639 | 0.06813891 | 4.000000 | 0.07541609 | [0.007237526, 0.02556759] |
| Phase 1 / cool@20 | M1 | 0.009588521134 | 0.01728028 | 0.16948883 | — | — | [0.005395326, 0.03132673] |
| Phase 1 / cool@20 | M2 | 0.007769807895 | 0.01504501 | 0.06963880 | 4.000000 | 0.07469847 | [0.006644199, 0.02546340] |

Combined M2 coefficients, in vocab order 8192/32768/50432:

- Const: E = (0.1181114805, 0, 0.01439180949), A = 4.834439003.
- Cool@20: E = (0.1087649040, 0, 0.01197852817), A = 4.726389865.

All coefficients are nonnegative; beta = alpha + delta > alpha. M2 RSS is no larger than M1 RSS at every one of the 1,204 independently evaluated c/model-data settings. All fitted minima are inside their reported profile intervals.

The 112 scalar comparisons comprise 72 fit/profile/statistic fields, 24 group-intercept coefficients, four dBIC values and 12 P3 fields. Apart from L3, all match at four significant digits. The largest profile-array discrepancy before rounding is 1.0723372e-6, for combined const M2 at c = 0.05: saved RSS 0.0248575011594 versus independently optimized 0.0248564288222. At c = 0.02 the difference is 4.9839212e-8. These small nonlinear-search errors change neither four-significant-digit profile endpoints nor P1.

| Data / schedule | Wald z(B), all E columns | SE(B) | Wald z, zero E columns omitted | dBIC |
|---|---:|---:|---:|---:|
| Both / const | 0.8555680 | 0.04622034 | 0.9118426 | -5.804250 |
| Both / cool@20 | 0.7789545 | 0.04461691 | 0.8320104 | -6.075425 |
| Phase 1 / const | 1.385310 | 0.05443987 | 3.449930 | 0.3875521 |
| Phase 1 / cool@20 | 1.336737 | 0.05588119 | 3.389865 | -0.4927579 |

I computed covariance from the direct SVD pseudoinverse of the column-scaled Jacobian, independently of the code's pseudoinverse of its Gram matrix. The Jacobian columns are group intercepts, A, alpha, B, beta. B remains the second-last column after dropping any intercept columns, so **analyze.py:226 is correctly indexed**. The ordinary Wald degrees of freedom are 40 - 7 = 33; dropping the one zero intercept gives 34. For phase 1 they are 23 and 24. c is held fixed for this Wald statistic. dBIC uses n log(RSS1/RSS2) - 2 log(n), equivalent to BIC1 - BIC2 with k1 = G + 3 = 6 and k2 = G + 5 = 8, including c.

| P3 schedule | Training points | Predicted phase-1 points | c | alpha | Mean residual | Positive |
|---|---:|---:|---:|---:|---:|---|
| Const | 18 | 20 | 0.15983980 | 0.11241244 | -0.08245376239 | 1/20 = 0.05 |
| Cool@20 | 10 | 20 | 0.16821802 | 0.08691550 | -0.04872537859 | 3/20 = 0.15 |

Const uses 10 own large-body points plus eight Porian untied-50k points at widths 384, 480, 576, 640, 704, 832, 1024 and 1120, with Porian N_emb = 2(N_total - N_nonemb). Cool@20 uses its own 10 large-body losses and no Porian losses. The actual cutoff is N_nonemb >= 17.6e6, including w384 at 17,694,720. Both predict only the 8k and 50k groups. The independently recomputed const P3 profile set is [0.06985435, 0.26608566], confirming results.md:23. P3's raw-residual convention is observed minus predicted.

**Bootstrap, including the sampling-noise check.**

I independently generated 240 fresh resamples per schedule with seeds 880000 through 880239. At a point with three seeds, I sampled its three seed losses with replacement and averaged them; otherwise I added a randomly sampled residual to that point's fitted M2 prediction. The residual pool is uncentered and pooled over the schedule's points, matching the implemented procedure. Every resample refits c, alpha, delta and all nonnegative linear coefficients.

After the initial comparison suggested tail sensitivity, I also generated all 1,000 original-seed resamples per schedule, seeds 20261130 through 20262129, from the committed fitted M2 prediction. These use an independent optimizer and the same generator inputs, eliminating Monte Carlo sample selection as an explanation for paired discrepancies. The final independent optimizer includes the explicit delta = 4 face and extra interior starts; the first differential-evolution-only pass missed a few shallow basins, so I do not use that preliminary result as evidence against the repository.

| Schedule / calculation | Refits | SD(B) | z = B_hat / SD | Share B = 0 | 95% percentile interval |
|---|---:|---:|---:|---:|---|
| Const / committed | 1000 | 0.01116884 | 3.540627 | 0 | [0.02139952, 0.06669680] |
| Const / independent fresh seeds | 240 | 0.01079307 | 3.663897 | 0 | [0.02138978, 0.06437178] |
| Const / independent original seeds | 1000 | 0.01090802 | 3.625285 | 0 | [0.02207363, 0.06662554] |
| Cool@20 / committed | 1000 | 0.4807014 | 0.07229993 | 0.175 | [0, 0.1897788] |
| Cool@20 / independent fresh seeds | 240 | 0.3380605 | 0.1028061 | 0.200 | [0, 0.1982711] |
| Cool@20 / independent original seeds | 1000 | 0.4766323 | 0.07291716 | 0.169 | [0, 0.1866062] |

The fresh-seed aggregate differences are compatible with sampling noise. The matched-seed differences measure optimizer variability, not sampling variability; their aggregate size is smaller than the fresh-sample Monte Carlo uncertainty. As a diagnostic, resampling the 240 independent B estimates 20,000 times gives an SD-estimate standard error of 0.0005094 for const and 0.1508 for cool@20. Its empirical 95% ranges for estimated SD are [0.009773, 0.011757] and [0.03611, 0.56189], respectively; both include the committed SD. The corresponding upper-percentile uncertainty ranges also include the committed q975. These are Monte Carlo diagnostics, not new scientific confidence intervals; rare tails make the cooldown estimate particularly unstable. The independently optimized original-seed cooldown maximum B is 4.73348.

There nevertheless are **deterministic optimizer failures**, documented below. I reran the repository's bootstrap for 240 original-seed const draws and all 1,000 original-seed cool@20 draws, recording parameters/RSS in memory. The instrumented calculations exactly match direct _boot_one calls on the 240 additionally cross-checked draws. Under the available library versions, the literal 1,000-draw cooldown rerun gives SD **0.2679163**, z **0.1297221**, zero share **0.184**, and interval **[0, 0.1193279]**, rather than the committed summary. This same-seed difference is not Monte Carlo sampling variation. I cannot attribute it uniquely to an original-environment difference because that environment and its individual bootstrap fits are not recorded. The independent stronger optimizer supports the scale of the committed summary, while showing that the current search is numerically fragile.

Across all 2,480 final independent bootstrap fits, there were no negative coefficients or violations of c, beta > alpha, or delta <= 4. Across the 1,240 recorded repository refits, none returned M2 RSS greater than its same-c M1 RSS.

**Ranked findings, with replacements.**

**M1 — MEDIUM: the bootstrap's one-start coarse fit can miss a materially better M2 and corrupt c profiling.**

Location: experiments/11_e5_embedding_ladder_runs/analyze.py:199–203, :251–262, :334. Quoted implementation claim at :177: “b = 0 (the 1-term fit) allowed, so RSS_2 <= RSS_1.” That nesting property holds, but it does not establish an optimized M2 bootstrap refit.

On const bootstrap seed **20261147**, the repository returns c = **0.03653067594**, B = **0.04967565981**, RSS = **0.0181142745388**. An admissible independent fit gives c = **0.02573894343**, alpha = **0.07236513860**, delta = **4**, B = **0.04454221463**, RSS = **0.0171795246448**, with E = (0.1327545572, 0, 0.005160210429), A = 4.804783561.

At that better c, the repository's coarse fit returns **B = 0, RSS = 0.0187323225035**, while its own full fit returns **B = 0.04454221501, RSS = 0.0171795246448**. Thus the c search sees a spuriously elevated objective. My separate c = 0:0.05:3 grid plus bounded refinement reproduces the better c = 0.02573894381 and RSS = 0.0171795246448, so this is not a consequence of replacing the preregistered c grid with continuous global optimization.

A second witness is cool@20 seed **20261238**: repository c = 0.05, B = 0.04415501960, RSS = 0.0280200846716; independent c = 0.03401831680, B = 0.05345891151, RSS = 0.0263720408648. At the better c, the coarse fit again incorrectly selects B = 0.

In the recorded paired runs, independent optimization improves RSS by more than 1e-8 in **177/240 const** and **236/1000 cool@20** refits. None of those repository fits beats the final independent fit by more than 1e-8. These are optimization differences on fixed resamples, not sampling noise.

Suggested implementation correction: include an explicitly optimized delta = 4 candidate and sufficient interior starts in the coarse objective, then reprofile c using that reliable objective. Check each returned bootstrap solution against these fixed-seed witnesses. The issue is the nonlinear search, not the repaired linear NNLS.

**M2 — MEDIUM: the final full-grid refit can discard a better coarse-grid solution.**

Location: experiments/11_e5_embedding_ladder_runs/analyze.py:334–339, together with :185–209. The code keeps only c from the coarse profile and then starts fit2g again; it does not preserve the best coarse M2 parameters.

Cool@20 bootstrap seed **20261564**, at the returned c = **0.04362229930**:

| Candidate | RSS | B |
|---|---:|---:|
| Coarse fit already found by the code | 0.0131712969038 | 0.06071633555 |
| Final full fit returned by the code | 0.0133198832563 | 0.03566529857 |
| Independent NNLS/refinement at exactly that c | 0.0131712969038 | 0.06071633924 |

The final fit is worse than a solution already found. This happened in **5/1240** recorded repository refits at a threshold of 1e-10 RSS. It still stays below M1, so the nesting check does not detect the defect.

Suggested implementation correction: carry the full best coarse candidate, including coefficients and RSS, into the final refinement and retain it unless a lower-RSS candidate is found. The final bootstrap objective must not worsen during refinement.

Exact suggested text addition after the bootstrap discussion in experiments/11_e5_embedding_ladder_runs/results.md:21:

> Independent QA reproduces the bootstrap summaries within Monte Carlo variability, but finds optimizer-dependent individual refits: the coarse search can miss a lower-RSS solution, and the final full fit can discard a better coarse fit. The bootstrap summaries therefore remain numerically provisional pending those search fixes. P2 still fails on the independently reproduced Wald and dBIC statistics.

**M3 — MEDIUM: the current NNLS section retains the old analysis provenance.**

Location: experiments/11_e5_embedding_ladder_runs/results.md:18. Claims: “analysis analyze.py (ub9sc code, unchanged since e283f1f)” and “4 workers, about 32 minutes”.

The source changed in **a29bcbd**, as the reviewed diff and git history show. The current output's command header, experiments/11_e5_embedding_ladder_runs/out/phase2_nnls/analysis.md:1, records **--workers 40 --nboot 1000**. The 4-worker/32-minute account describes the earlier legacy analysis, not the NNLS artifact headed by results.md:17. Runtime itself is author-reported, not independently timed evidence in the artifact.

Exact replacement for results.md:18:

> Harness and model: collection by ub9sc (Claude Code, claude-sonnet-5-5; collection hashes and scheduler provenance are author-reported, without committed receipts). The NNLS analysis uses analyze.py as changed in a29bcbd; out/phase2_nnls/analysis.md records --runs raw/phase1 --runs raw/phase2 --nboot 1000 --workers 40. The earlier 4-worker, approximately 32-minute analysis belongs to the retained legacy output in out/phase2. Training used train.py on Sherlock L40S, according to the recorded metadata and collection account.

**M4 — MEDIUM: “phase-1 numbers did not change” and “legacy rule was already not binding” are false literally.**

Location: experiments/11_e5_embedding_ladder_runs/results.md:22. Quoted claim: “the phase-1 numbers did not change, the legacy rule was already not binding there”.

The saved phase-1 primary outputs show:

| Quantity | Legacy out/phase1 | NNLS out/phase1_nnls |
|---|---:|---:|
| B | 0.07516483996 | 0.07541594757 |
| RSS | 0.007501652179 | 0.007501578789 |
| Wald z | 1.380678323 | 1.385304881 |
| Bootstrap z | 12.32670725 | 12.15154351 |
| Bootstrap q975 | 0.08622014713 | 0.08707730391 |
| E_50432 | 2.61963e-11 | 0 |

The independent NNLS computation supports the new fit. c is almost unchanged and the P2 outcome is unchanged; the claimed numerical identity and nonbinding constraint are not.

Exact replacement for the quoted clause:

> the NNLS rerun leaves c approximately unchanged and P2 still fails, but changes primary B from 0.07516484 to 0.07541595, Wald z from 1.38068 to 1.38530, and bootstrap z from 12.3267 to 12.1515; E_50k reaches its zero bound

**M5 — MEDIUM: the phase-1 P3 paragraph mixes an unavailable phase-1 result with the completed phase-2 replication.**

Location: experiments/11_e5_embedding_ladder_runs/results.md:15, under the phase-1 heading at :9. It starts “P3 (reverse ladder): not run, needs phase 2” and then gives “Replication ... mean residual -0.0487 ... the cool@20 label is embedding accounting”.

Both schedules in out/phase1_nnls have P3 status “needs phase 2” and verdict “interim”. The -0.0487 value is correct for the combined-data replication, not phase 1 alone.

Exact replacement for results.md:15:

> - **P3 (reverse ladder), phase 1 alone:** unavailable for both schedules because no w384-and-up bodies are present. Both phase-1 results are interim c statements. The completed cool@20 P3 result (-0.0487 nats; 3/20 positive) belongs to the combined phase-2 analysis below.

**L1 — LOW: the phase-1 section and full-table links still foreground superseded legacy numbers.**

Locations and quoted claims:

- experiments/11_e5_embedding_ladder_runs/results.md:9: “Phase 1 result ... out/phase1/analysis.md”.
- :12: “Wald z(B) = 1.38”; “bootstrap ... z = 12.33 and 95% [0.063, 0.086]”.
- :39: “Full tables: out/phase1/analysis.md and analysis.json”.

Those are valid descriptions of the legacy artifacts, but are stale as the default phase-1 account in the updated report. Current primary NNLS numbers are Wald **1.385304881**, bootstrap z **12.15154351**, interval **[0.06339296497, 0.08707730391]**. The current replication has Wald **1.336729444**, dBIC **-0.4927579381**, bootstrap z **0.5623231104**.

Exact replacement for :9:

> ## Phase 1 result on all 92 rows (out/phase1_nnls/analysis.md, true NNLS, 1,000 bootstrap refits per schedule)

Exact replacement for :12:

> - **No second-term detection (P2 fails on both schedules).** Primary Wald z(B) = 1.39, dBIC = 0.39, and bootstrap z = 12.15 with 95% interval [0.063, 0.087]. Replication Wald z = 1.34, dBIC = -0.49, and bootstrap z = 0.56. Primary M2 beta = 4.06814 is alpha 0.06814 plus delta 4.0, the refinement's upper bound. The larger primary bootstrap z alone does not satisfy P2.

Exact replacement for the full-table sentence in :39:

> Current NNLS tables: out/phase1_nnls/analysis.md and out/phase1_nnls/analysis.json. The earlier legacy tables remain in out/phase1.

**L2 — LOW: the legacy-check description overstates its scope.**

Location: experiments/11_e5_embedding_ladder_runs/README.md:7. Quote: “the earlier legacy-solver outputs out/phase2, out/phase1 stay, out/phase2_legacy_check reproduces them with --solver legacy”.

out/phase2_legacy_check is a combined-data rerun with **--nboot 0**. It does not reproduce the phase-1 artifact or either old bootstrap. I separately executed the old 6c2b007 source and the current --solver legacy path in memory: both schedules' M1/M2 parameters and complete profile arrays match exactly, maximum numerical difference 0. The primary legacy B = 0, Wald z = 0, dBIC = -7.377758908 and P3 = -0.08245380165 reproduce. The new replication P3 calculation is an intentional extension, not a legacy-fitting regression.

Exact replacement for the quoted parenthetical scope:

> the earlier legacy outputs out/phase2 and out/phase1 are retained; out/phase2_legacy_check reproduces the combined-data legacy fits with --solver legacy --nboot 0, without rerunning their bootstrap

**L3 — LOW: three scalar fields differ at the requested four-significant-digit threshold.**

These are optimizer-tolerance differences, not wrong headline fits. The c refinement tolerance is 1e-5 at analyze.py:247; the c differences here are smaller than that. An independent analytic-gradient root check confirms c = 0.0378342012253 for combined cool@20 and c = 0.0150450049925 for phase-1 cool@20.

| Exact location | Saved value / 4 sig. | Independent value / 4 sig. | Suggested numeric replacement if four-significant-digit optimizer precision is required |
|---|---|---|---|
| experiments/11_e5_embedding_ladder_runs/out/phase2_nnls/analysis.json:1622, replication M2 c | 0.0378350389133 / 0.03784 | 0.0378342007204 / 0.03783 | 0.0378342012 |
| experiments/11_e5_embedding_ladder_runs/out/phase1_nnls/analysis.json:1505, replication M2 c | 0.0150447245251 / 0.01504 | 0.0150450051226 / 0.01505 | 0.0150450050 |
| experiments/11_e5_embedding_ladder_runs/out/phase1_nnls/analysis.json:1513, replication M2 E_32768 | 0.00318653689347 / 0.003187 | 0.00318639314952 / 0.003186 | 0.0031863931 |

Regenerate numerical artifacts after tightening/refining the optimizer rather than manually patching isolated JSON fields. None of these changes the displayed prose c values, coefficient nonnegativity, P1, P2 or the verdict.

**Decision rule, read directly from the preregistration.**

I reread experiments/dm2_real_ladders/PREREG.md:279–302 and Amendments 1 and 2 at :386–414 and :430–453.

- **P1** uses the **M2 95% profile set of c**, not M1's set: one connected interval with width <= 0.5. The independent combined widths are **0.03746445 const** and **0.03674712 cool@20**. Both pass.
- **P2** is the conjunction of **ordinary Wald z(B) > 2 at M2's best c**, **BIC1 - BIC2 > 2 with c counted in both models**, and **bootstrap z = original fitted B / sample SD of refitted B > 2**. The zero-intercept-dropped Wald number is sensitivity-only and is not substituted into P2. Const fails Wald and dBIC even though bootstrap z exceeds 2. Cool@20 fails all three. Thus P2 fails on both schedules.
- **P3** uses the **mean observed-minus-predicted residual** from the large-body-only M1 at its best c, plus the **share of positive residuals** on eligible phase-1 points. It does not use a z score, BIC, or the mean absolute residual. Embedding accounting needs |mean residual| <= 0.05; dark matter needs mean > 0.05 and share positive >= 0.8, together with P1 and P2.

With P1 true and P2 false, const's mean -0.08245376 is outside the band, giving **undetermined**. Cool@20's mean -0.04872538 is inside by **0.00127462 nats**, giving **embedding accounting** on that schedule. The schedules agree on the small fitted c and P2 failure, but **do not agree on their mechanical verdict**. The rule's schedule-disagreement clause therefore gives **overall undetermined**.

Amendment 1 makes the anchors untied-50k and counts Porian embeddings twice. Amendment 2 supplies the G1 raw-loss windows. Independently read G1 means are 4.732059627 and 4.560555222, inside [4.695, 4.795] and [4.501, 4.601]. G2 is 3.757170204 - 3.771 = -0.013829796 nats, inside +/-0.05. The code intentionally leaves these gates and schedule agreement for manual review, as its comment and README disclose.

These labels apply to the implemented P3 subset specified in the QA request. The preregistration says “all phase-1 points”; the available large-body groups support only 20/30, excluding all 10 32k points. This deviation is already disclosed in results.md:23 and README.md:18. It is not silently treated as a completed all-30-point prediction here. Likewise, cool@20's own-only large-body fit is distinguished from the const fit that includes Porian.

**Remaining code and text checks.**

- The diff's NNLS replacement selects a genuine constrained solution when the unconstrained coefficients are negative. Its fast path inherits fitlib.py's 1e-12 ridge perturbation; the independent SVD checks above find no material discrepancy on the tested designs or reported fits.
- The Wald B-column indexing and reduced degrees of freedom are correct. Neither sensitivity Wald value is used in the verdict.
- fit2g initializes from M1 and accepts only RSS improvements, preserving same-c nesting. No returned or saved main fit violates coefficient signs, beta ordering or the delta upper bound.
- cool@20 P3 selects cool@20 losses at analyze.py:442 through the kind argument passed at :516, and receives por=None. It does not accidentally use const losses or Porian losses.
- The bootstrap constructs predictions/residuals from the current schedule's M2 fit at :324–327 and refits parameters at :334–339. I found no stale-fit-parameter reuse. Findings M1 and M2 concern failed optimization/candidate retention, not stale bootstrap inputs.
- The legacy numerical fit path is unchanged on the real data, as verified by direct old-source/current-source comparison. Extra solver metadata and replication bootstrap/P3/verdict are deliberate additions.
- All 20 phase-2 const/cool@20 losses printed in results.md:19 match raw files at their displayed precision. There are 528 evaluations from 102 runs; every phase-2 file records const plus cool@5, cool@10 and cool@20, confirming 40 completed legs. The raw gpu_seconds sum is **107.4114275546 hours**, confirming 107.4 rather than independently verifying the author-reported Slurm 107.5.
- The 15 paired T0 means and 30 t-interval endpoints reproduce, with maximum absolute difference 2.4029e-12. The stated four intervals excluding zero are correct. Tokenizer-control differences recompute as **-0.05411803** and **-0.02264934**. The LR-check list is empty because no nondefault-LR rows are collected, not because such a sweep was independently shown to pass.
- The phase-1 and phase-2 fit numbers in experiments/11_e5_embedding_ladder_runs/README.md:7 and the E5 index entry in experiments/README.md:29 agree with the current artifacts and independent recomputation, subject to the explicit bootstrap caveat and L2.
- experiments/RESULTS.md has **no direct E5 phase-2 NNLS summary** to compare. Its E5 c = 0.016594 references at :74 and :78 describe historical phase-1 M1 inputs to experiments 20 and 21, not current combined M2 estimates; that phase-1 M1 value still recomputes. The corresponding historical entries in experiments/README.md:38–40 are not stale replacements for the new combined fit.
- I found **no remaining unqualified current-fit assertion** of B = 0, Wald z = 0.00, dBIC = -7.38, or an “unfixed solver” in the four requested prose files. Those numerical strings in results.md:21 describe the explicitly retained legacy run; B = 0 also appears in bootstrap-zero shares and the null control. They are not stale current-fit claims. The misplaced P3 paragraph is M5; the completed replication is now present.
- The historical positive-control profile-set inconsistency is still explicitly disclosed at results.md:33: its interval excludes its own fitted minimum. The NNLS change does not repair profile_set's interpolation logic. All eight real-data M1/M2 minima checked here are contained in their sets. The old control numbers are historical evidence, not a newly rerun validation of this commit.

Reproducibility details: main differential-evolution seed 49772; independent fresh-bootstrap seeds 880000–880239; matched-bootstrap seeds 20261130–20262129; Monte Carlo error diagnostic seed 3481. The report records a complete parameter witness for the coarse-search failure and a same-c RSS/B witness for the candidate-retention failure. Computation and source-comparison code ran in memory with PYTHONDONTWRITEBYTECODE=1; no scratch scripts or result files were created in the repository. The only review-authored output is /lfs/skampere1/0/brando9/dm_qa_nnls/reports/nnls.md.

TLDR-end: [dark-matter: NNLS QA] The corrected main fits, P3 values and overall undetermined verdict are supported. Fix bootstrap search/candidate retention and the listed stale prose; no scientific conclusion is re-judged here.
