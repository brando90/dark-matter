# Experiment 41 • Large-width training • 12-30-2026

[Results](https://github.com/brando90/dark-matter/blob/main/experiments/41_large_width_count_and_fresh_tokens_start_30Dec2026/results.md)

**As of 12-30-2026.** Planned 40 independent starts, 56 endpoints, 16 paired comparisons. No measurements yet. See [preregistration](PREREG.md).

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
