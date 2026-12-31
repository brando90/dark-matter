# Experiment 41 • Counting embeddings and changing tokens at larger widths • 12-30-2026

[Results](https://github.com/brando90/dark-matter/blob/main/experiments/41_large_width_count_and_fresh_tokens_start_30Dec2026/results.md) · [Companion Google Doc](https://docs.google.com/document/d/1-mMekXELM443CaGODx2672MOltVYtQN2HLnByrkKljQ/edit) · [Frozen plan](https://github.com/brando90/dark-matter/commit/b0276e47ac6330987cc8c45ec362bada888b083b) · [Raw observations](raw/) · [Machine-readable summary](out/summary.json)

**As of 12-30-2026.** One of the two registered claims passed. At 146.1–261.6 million body parameters, fresh tokens helped in all 16 pairs. Their average advantage fell inside the 0.030-nat equivalence margin. Counting embeddings worsened all four held-out forecasts, but even the body-only model failed the control for attributing curvature to counting. Joint confirmation failed.

This was a **480-step stress test**, with only 0.0160–0.0185 training tokens per body parameter. The earlier 12-to-36-token schedule would require billions of distinct tokens at these sizes. The new observations extend the size range, while the different schedule prevents inferring what size alone caused.

## Registered decisions

| Claim | Measurement | Decision |
|---|---|---|
| H41a. Does including embeddings amplify the second-term statistic beyond its one-term body-only null? | 10 width means from 40 starts. Body statistic 3.5017, full count 11.0170, difference +7.5153. Paired p = 0.00900, Holm p = 0.00900. Body-only control p = 0.02700. | **Not supported.** The paired p misses 0.00125. The control had to stay at or above 0.05. |
| H41b. Is the common fresh-minus-repeat shift within ±0.030 reference nats? | 16 starts across four widths. Mean −0.01765, descriptive 95% interval [−0.02275, −0.01256]. Exact equivalence p = 0.00042725, Holm p = 0.00085449. All four width means lie inside the margin. | **Supported for this schedule.** Two individual pairs exceed the margin in magnitude. Equivalence of the shift allows a small gain. |

Holm correction at 0.05 covers exactly two hypotheses. The additional raw p < 0.00125 cutoff is the first-step threshold from Experiment 39, held fixed here. Experiment 41 did not enter that historical family. Only H41b meets all registered conditions. The adjusted p-value for H41a cannot override its failed body-only control or the stricter raw cutoff.

For H41a, 35/3,999 simulated differences met or exceeded the observed contrast under the paired one-term null. The corresponding 95% Clopper–Pearson interval for the simulation tail is [0.00610, 0.01215]. For the control it is 107/3,999 [0.02198, 0.03224]. Both p-values use the plus-one correction. These intervals describe Monte Carlo error only. The fitted additive Gaussian noise standard deviation was 0.05123 nats. Observed seed variation differs by width. Failure of this model check leaves both noise misspecification and missed structure plausible.

For H41b, the lower and upper sign-flip tails are 28/65,536 and 1/65,536. We take their maximum. Exact enumeration assumes independent symmetric deviations around a common shift conditional on this corpus. The percentile interval resamples paired starts 9,999 times within fixed widths. It excludes uncertainty across corpora, width choices and schedules. With four pairs per width the interval can understate sampling variation. Mean gains increased across the four widths from 0.0151 to 0.0213 nats. This pattern puts the common-shift assumption in question. No per-width hypothesis tests were run.

## Forecasts on the four largest widths

One-term fits trained only on the six smaller fresh means overpredict loss on every held-out width. Body-only root mean square error is 0.21952 nats versus 0.26147 when including embeddings (1.191×). Both models miss the largest width by more than 0.31 nats. The observed loss curve steepens again as log size grows. A nonnegative sum of inverse powers can only flatten in log size. This is a descriptive forecast comparison on four targets. It does not establish that either count captures the mechanism.

| Body parameters (M) | Observed loss | Body forecast | Body error | Full forecast | Full error | Mean fresh − repeat |
|---:|---:|---:|---:|---:|---:|---:|
| 146.113 | 6.99247 | 7.10563 | +0.11316 | 7.13309 | +0.14062 | -0.01511 |
| 179.712 | 6.90014 | 7.05787 | +0.15773 | 7.09426 | +0.19413 | -0.01692 |
| 218.104 | 6.78133 | 7.01543 | +0.23410 | 7.06092 | +0.27960 | -0.01733 |
| 261.607 | 6.66080 | 6.97744 | +0.31665 | 7.03206 | +0.37126 | -0.02126 |

[Forecast errors and 16 paired differences](../../latex/icml2027_dark_matter/figures/fig_exp41.pdf). Error is prediction minus observed loss. All losses are in reference nats.

## Full fresh-data ladder

| Width | Body count | Tokens seen | Fresh mean (four starts) | Sample standard deviation |
|---:|---:|---:|---:|---:|
| 256 | 3,407,872 | 61,440 | 8.61432 | 0.05598 |
| 320 | 6,656,000 | 122,880 | 8.20038 | 0.02782 |
| 384 | 11,501,568 | 184,320 | 7.95663 | 0.01447 |
| 448 | 18,264,064 | 307,200 | 7.76540 | 0.01676 |
| 576 | 38,817,792 | 675,840 | 7.49346 | 0.01661 |
| 704 | 70,873,088 | 1,290,240 | 7.28219 | 0.01182 |
| 896 | 146,112,512 | 2,641,920 | 6.99247 | 0.00718 |
| 960 | 179,712,000 | 3,256,320 | 6.90014 | 0.01549 |
| 1024 | 218,103,808 | 3,932,160 | 6.78133 | 0.01210 |
| 1088 | 261,607,424 | 4,730,880 | 6.66080 | 0.00977 |

Batch rounding changes the token budget most at the small end of the ladder. Widths 320 and 384 see 0.0185 and 0.0160 tokens per body parameter, respectively. That variation could affect the fitted curvature.

## Design sensitivity and provenance

At most 3 of 3,999 simulated exceedances can pass the registered strict threshold. If the true simulation tail is 0.00025 or 0.00125, the binomial probabilities of at most three exceedances are 98.10% and 26.50%, respectively. Under independent zero-mean Gaussian differences with standard deviation 0.010, all 16 differences land inside the margin with probability 95.77%. This sufficient condition makes both sign tails minimal, assuming shifts stay clear of the numerical tie tolerance. These calculations describe assumed distributions. They do not establish power on the measured ladder.

[Training and analysis methods](README.md) · [Execution checkpoint](CKPT_exp41.md) · [Checksums](out/sha256.json). One NVIDIA H200, PyTorch 2.11.0+cu130, bfloat16 mixed precision, 40/40 starts, 56/56 final scores, 16/16 pairs. No substituted runs, no missing endpoints, no paid calls ($0.00). All remote hashes matched the download. The worker exited successfully and the device returned to zero memory and utilization.

## Run history

**As of 12-30-2026 20:48 Central.** Planned 40 independent starts, 56 endpoints, 16 paired comparisons. No measurements yet. See [preregistration](PREREG.md).

**As of 12-30-2026 20:51 Central.** [Plan](https://github.com/brando90/dark-matter/commit/b0276e4) and [trainer](https://github.com/brando90/dark-matter/commit/97953df) pushed. The first start at width 1088 took 54.39 s. Score files are arriving. Final tests await the registered sample.

| Check | Expected | Observed | Status |
|---|---|---|---|
| Train and validation | Pinned, distinct files and shifted targets | Hashes match and next-token shift checked | Pass |
| Chance baseline | log(8192) | 9.010914 unscaled nats | Pass |
| Initial model | Within 2 nats of chance | 9.034662 (manual 9.034661, blank inputs 9.083426) | Pass |
| Fixed batch | Loss falls after 32 steps | 0.159840 unscaled nats | Pass |

[Sanity receipt](raw/sanity_0.json). The sanity model is excluded from all estimates. Shared windows between runs are allowed. The split checks do not certify text deduplication.

**As of 12-30-2026 20:54 Central.** First seed complete across all ten widths. 10/40 starts, 14/56 final evaluations and 4/16 matched pairs saved. No final tests run yet.

**As of 12-30-2026 20:58 Central.** Two full seeds and the first pair of seed 2 are on disk (21/40 starts, 30/56 evaluations, 9/16 pairs). Matched run specifications and regenerated window fingerprints for all 21. No interim hypothesis tests.

**As of 12-30-2026 20:59 Central.** Three seeds complete at each width. 30/40 starts, 42/56 evaluations and 12/16 pairs. All 30 saved training specifications and stream fingerprints reproduced.

**As of 12-30-2026 21:04 Central.** All starts complete. Registered analysis and verification complete. See the decisions above.

**As of 12-30-2026 21:20 Central.** [Light QA and fixes](qa/RECONCILIATION.md) complete. The review led to a narrower interpretation of the forecast errors and a warning about variation in the fresh-data benefit across widths. The registered tests, measurements and decisions are unchanged. No pending jobs.
