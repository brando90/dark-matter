# Independent ICML 2027 Area Chair & statistical audit

**VERDICT: FIX_REQUIRED — 4/10, Reject.**

[Commit `6c29f7b`](https://github.com/brando90/dark-matter/commit/6c29f7b28cf64d59de4862fc1a48372953eea7fa) contains substantial, genuinely useful experimental work. The strongest contribution is the demonstration that parameter accounting can radically change scaling-law conclusions. The weakest is the claim that the experiments establish calibrated exclusion bounds and clean causal explanations.

I would reject this version because several headline conclusions exceed what the experimental design establishes.

## Independent verification

I inspected the requested files, both trainers, both analysis pipelines, their imported statistical routines, all **130 committed raw run records**, the ranked README, and the compiled submission PDF. I independently recomputed key statistics and performed additional held-out sensitivity checks.

| Check | Result |
|---|---|
| Exp 34 complete records | 90/90 unique jobs |
| Exp 35 complete records | 40/40 unique jobs, 120 evaluations |
| Exp 34 pooled repetition effect | −0.713486 nats, reproduced |
| Exp 34 pooled fresh-data effect | −0.012144 nats, reproduced |
| Exp 34 convolutional embedding weight | 0.057588, reproduced |
| Exp 35 root-mean-square seed standard deviation | 0.057012, reproduced |
| Exp 35 unconstrained fast coefficient | −0.208584, reproduced |
| Manuscript verification script | 83/83 tokens matched |
| PDF | 10 pages, main text ends on page 7 |

The arithmetic largely checks out. **The interpretation is the problem.**

## CRITICAL

### C1. Experiment 35 does not pass its complete preregistered control gate

`35/PREREG.md:28` · `run_exp35.py:144–183,239–240` · `35/results.md:19–23` · `00_main_icml2027.tex:61,82,305,362`

The preregistration requires both acceptable Type-I error **and** a synthetic unanchored bound ≤0.05 nats at seed standard deviation ≤0.006.

The implementation measures three Type-I error counts. It never computes the required synthetic bound.

Furthermore, 4/30 false positives is 13.3%, with an exact 95% binomial interval of **3.8%–30.7%**. That satisfies the declared count threshold but provides weak evidence of nominal 5% calibration. The synthetic joint noise is independent and homogeneous, unlike the observed training trajectories.

**Fix [p 10/10]** Mark G35-1 incomplete. Validate coverage and power under observed width-dependent variance, correlated budget branches and the actual fitting procedure. Withdraw the universal controls-first claim until demonstrated.

### C2. The manuscript substitutes a different statistic for Experiment 35's unfavorable result

`35/PREREG.md:30` · `run_exp35.py:263–274,314–316,344–349` · `35/out/summary.json:112–256,444–461` · `00_main_icml2027.tex:305,316–322`

The preregistered joint likelihood-ratio test (LRT) gives:

| Embedding weight | Joint test statistic | p-value | Reject? |
|---|---:|---:|---|
| 0 | 0.000000343 | 0.450 | No |
| 0.04 | 0.000000152 | 0.545 | No |
| 1 | 0.0742 | **0.440** | **No** |

Table 4 substitutes **+0.675 nats from a different one-dimensional fit** into the final column of joint test statistics. The hypothesis checker only checks non-rejection at zero.

The full-count statistic increases, but the joint test does not reject. The manuscript omits this material result.

My additional leave-one-width-out joint prediction check, holding out all three budgets together, produces root-mean-square error (RMSE) of **0.0776 at c=0 versus 0.0737 at c=1**. Full counting actually predicts slightly better on this particular dataset. Eight widths provide limited precision.

**Fix [p 10/10]** Restore the complete joint statistics, separate the one-dimensional coefficient into another column, and report H35-2 as partial support. Remove the universal recommendation to never count embeddings.

### C3. The tight Experiment 35 upper bound is highly assumption-sensitive

`35/results.md:55–65` · `35/out/summary.json:258–373,428–434` · `run_exp35.py:89–120,291–307` · `32/run_exp32.py:223–239,446–457`

At fixed exponent separation δ=0.67, the same underlying data produce:

| Analysis | Reported upper bound, nats |
|---|---:|
| 40 observations, independent wild bootstrap | 0.06 |
| 40 observations, width-cluster bootstrap | 0.04 |
| Eight width means | **0.32** |
| 24 joint means, independent bootstrap | 0.18 |
| 24 joint means, width-cluster bootstrap | **0.44** |

I enumerated all 256 width-sign configurations and reproduced the 0.04 versus 0.32 discrepancy. It survives removal of Monte Carlo sampling noise.

More damagingly, changing the loss-floor constraint from \(E\ge1\) to Experiment 29's \(E\ge0\) moves the 40-observation independent bound from **0.06 to 0.14**, and the eight-mean bound from **0.32 to 0.39**.

The unrestricted coefficient is negative, and the fitted floor binds. The advertised **>8× improvement** compares different designs, aggregation levels and floor constraints. The clustered 1D analysis was also added in the completion commit `06f3fe1`.

**Fix [p 10/10]** Present every bound together, explicitly label the added analysis, harmonize the Experiment 29 comparison, validate coverage under misspecification, and remove unconditional exclusion language from the abstract.

### C4. Experiment 34A does not identify a pure optimization-step effect

`34/PREREG.md:4,13–26` · `train_exp34.py:338–355,362–381` · `34/results.md:35–40` · `00_main_icml2027.tex:47,194`

The claimed identical learning-rate schedule is false. The trainer implements `min(100, round(0.05 * steps))` after a lower cutoff.

| Width | Short warmup | Repeated/fresh warmup |
|---|---:|---:|
| 96 | 32 | 97 |
| 128 | 39 | 100 |
| 160 | 55 | 100 |
| 192 | 65 | 100 |

Cooldown duration, optimization history, cumulative weight decay and repeated exposures also change.

The 98.3% arithmetic is correct as a path-specific decomposition. Its interpretation as a pure causal fraction is unsupported. The fresh-data contrast is −0.0121 [−0.0295, +0.0052] nats, which does not establish practical equivalence.

**Fix [p 10/10]** Describe the effect as the gain from extending training on repeated data under this schedule. For causal attribution, rerun with identical initial warmup, shared checkpoints, matched cooldown branches and a prespecified equivalence margin.

### C5. Mandatory ICML 2027 disclosure is missing

`00_main_icml2027.tex:347–351`

The manuscript goes directly from Impact Statement to References. ICML 2027 requires an AI Disclosure Statement for every submission, including those without substantive AI use. [Official author instructions](https://icml.cc/Conferences/2027/AuthorInstructions) · [Generative AI policy](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors)

**Fix [p 10/10]** Add an accurate, unnumbered disclosure before References covering the actual research, coding, analysis, verification and writing assistance. This is a submission-compliance blocker.

## MAJOR

### M1. Experiment 34B's optimized prediction result contains selection leakage

`run_exp34.py:99–112,347–374,394–418` · `34/results.md:59–69` · `00_main_icml2027.tex:46,195`

The same cross-tie prediction errors select the optimal \(c\) and measure its performance. The advertised **15.32× strictly out-of-sample** comparison is optimistically selected.

I repeated the fixed-\(E=1.8\) analysis with an outer held-out width and inner cross-tie optimization.

| Embedding weight | Nested held-out RMSE |
|---|---:|
| 0 | 0.03645 |
| 0.04, fixed | **0.02053** |
| Optimized continuously | 0.02539 |
| 1 | 0.23466 |

Full counting still performs poorly. Continuous optimization loses to the previously available 0.04 baseline.

**Fix [p 9/10]** Report nested prediction results. Retain the 7.13× fixed-comparator finding and distinguish descriptive profiling from predictive performance.

### M2. Numerical optimizer noise contaminates the null LRT

`26/part_b_crosscorpus.py:85–91,106–120,129–153` · `35/out/summary.json:113–135`

The \(c=0\) alternative has exactly zero fast coefficient. Refining the null optimizer reduces its residual sum of squares from 0.100173100679 to 0.100173099246, matching the alternative to numerical precision.

The reported \(T=3.43\times10^{-7}\) is optimization error. The procedure nevertheless assigns \(p=0.450\). Its own zero-statistic branch would return \(p=1\).

**Fix [p 9/10]** Reuse the better null-equivalent fit, enforce numerical nesting tolerances, and rerun affected bootstrap statistics.

### M3. Architecture dependence remains unproven

`run_exp34.py:138–179,389–392` · `00_main_icml2027.tex:166–178,195,306,338`

Five convolutional widths yield only \(2^5=32\) distinct width-sign bootstrap configurations. The 1,000 draws repeatedly sample them. The ordinary bootstrap ignores paired structure. Dense and convolutional estimates also come from different vocabulary models and training designs.

A dense interval containing zero cannot establish exactly zero. Comparing separate intervals cannot establish a causal architecture interaction.

**Fix [p 9/10]** Run both architectures on the same widths, vocabulary, budget, schedule and paired seeds. Estimate the difference in embedding weights directly.

### M4. Theorem 2 overstates its asymptotic result

`00_main_icml2027.tex:103–106,129–130`

The impossibility of a globally constant positive weight is useful. However, the proposed solution \(c_{\mathrm{eff}}\propto N_0^\eta\) makes \(c_{\mathrm{eff}}\kappa N_0^{-\eta}\) constant. Increasing width alone cannot justify the small-argument expansion used to derive its coefficient.

Moreover, Spearman correlations 0.9879 and 0.9758 do not support strict empirical monotonicity across distinct widths.

**Fix [p 8/10]** State the exact implicit equation, specify existence and branch conditions, and describe the displayed coefficient as a small-gap approximation.

### M5. The fixed-ratio 1D model is structurally misspecified

`00_main_icml2027.tex:72–77,112–118,301–305`

Substituting \(D=rN\) into the paper's own additive law gives \(E+AN^{-\alpha}+Gr^{-\gamma}N^{-\gamma}\). Dropping the data term generally changes the model family.

Consequently, a second fitted power in a fixed-ratio slice need not represent an irreducible parameter effect. This directly affects the interpretation of +0.6751 nats and the exclusion bounds.

**Fix [p 9/10]** Make joint inference primary and explicitly qualify the 1D estimates as effective curvature diagnostics.

## MINOR

- **Preregistration provenance.** Both `results.md:13` attribute analysis scripts to `2c4392e`. They first appear at `9801966`. The protocols and trainers are present at the earlier commit.
- **Budget tolerance.** `35/PREREG.md:19–21` promises ±0.6%. `35/out/summary.json:81–82` reaches 23.85185, a −0.6173% deviation. Small, but technically outside tolerance.
- **Uncertainty.** `34/PREREG.md:26` promises share confidence intervals. `run_exp34.py:259–289` supplies point estimates only. At width 96, the exact two-sided fresh-data sign-flip p-value is 0.0625.
- **Verification weakness.** `verify_paper_numbers.py:118–143` searches for numbers anywhere in the manuscript. It cannot detect swapped estimands, missing results or incorrect associations. The 83/83 result is genuine but insufficient.
- **Anonymity.** `00_main_icml2027.tex:9,27–40,350` and PDF metadata pass inspection. However, `Makefile:14–17`, `_build/00_main_icml2027.fls:1`, and `worker_exp34_35.sh:6–8` expose identities or machine paths. Do not submit the raw repository.
- **Formatting.** The local `icml2027.sty:112` identifies version 2.0 dated 12-02-2026. The compiled paper has seven body pages and embedded fonts, including CID TrueType figures. Remove `nosep` at `00_main_icml2027.tex:11` and address the Type-1-only instruction. I could not independently compare the official ZIP byte-for-byte. [Official formatting instructions](https://media.icml.cc/Conferences/ICML2027/styles/example_paper.pdf)
- **README overstatement.** `README.md:28,31` calls these experiments causal proof and describes the objections as closed. Both descriptions should be downgraded.

## Honest Verdict

These are my subjective submission-level forecasts, conditional on the current scientific evidence. They are not calibrated conference statistics. I assess this as a Negative Results contribution under [ICML 2027's contribution criteria](https://icml.cc/Conferences/2027/ContributionTypes).

| Dimension | Assessment |
|---|---|
| Originality | 6/10 |
| Empirical effort | 9/10 |
| Statistical soundness | 3/10 |
| Clarity and focus | 4/10 |
| Potential significance | 7/10 |
| Reproducibility | 7/10 |
| **Overall score** | **4/10 — Reject** |
| Acceptance, current submission | **5–15%** |
| Acceptance after disclosure and scientific corrections | 25–40% |
| Acceptance after convincing independent validation | 45–65% |
| Oral, current submission | <0.5% |
| Best Paper Award, current submission | <0.01% |
| Reviewer confidence | High on the audited experiments |

## Highest-leverage path to acceptance

1. **[p 10/10] Repair statistical inference and disclosure.** Correct C1–C5 before investing in additional model scale.
2. **[p 9/10] Make genuinely held-out extrapolation the decisive experiment.** Freeze competing laws before revealing several larger, unseen widths. Compare prediction error against strong tuned baselines with paired uncertainty.
3. **[p 9/10] Demonstrate architecture interaction directly.** Use matched dense and convolutional training designs.
4. **[p 8/10] Rewrite the paper around one contribution.** Lead with parameter-accounting sensitivity and predictive consequences. Move the reinforcement-learning boundary study and experiment inventory out of the central narrative. Cut the overloaded abstract substantially.

**What would change my vote?** A prospectively frozen experiment showing that the proposed accounting and hyperparameter corrections consistently improve extrapolation to genuinely unseen larger models, alongside credible coverage for the claimed exclusion bounds.

The project has a publishable core. Its present manuscript spends too much credibility claiming that competing explanations have been eliminated.

No repository changes were made. The audit used the pinned local commit and existing records. Read-only permissions prevented refreshing Git state and appending the shared completion log. No GPU retraining or full bootstrap campaign was performed.

**TLDR-end:** [dark-matter: ICML 2027 audit] **FIX_REQUIRED.** The main arithmetic reproduces, but causal attribution, calibration, selective statistical reporting and missing mandatory disclosure prevent a defensible acceptance recommendation.