# Complete-grid inversion audit — 12-30-2026

**Status:** COMPLETE — 153/153 planned margin evaluations; 3/3 numerical gates passed.
**Last updated:** 12-30-2026 12:26 CST.
**Frozen plan:** [PREREG.md](PREREG.md), committed and pushed at [88e97f1](https://github.com/brando90/dark-matter/commit/88e97f1) before bootstrap evaluation.

The binary-search result agrees with the complete-grid acceptance boundary on all three selected surfaces. No accepted margin lies above its returned value, and there are no reject-to-accept transitions. This numerical audit does not validate confidence coverage: Experiment 36's 86.5–89.0% coverage failure remains in force.

| Surface | Observations / width clusters | Margins evaluated | Binary threshold (nats) | Largest non-rejected margin (nats) | Reject-to-accept transitions | Numerical gate |
|---|---:|---:|---:|---:|---:|---|
| porian_rw | 67 / 16 | 51 | 0.06 | 0.05 | 0 | PASS |
| porian_owt2 | 67 / 16 | 51 | 0.07 | 0.06 | 0 | PASS |
| exp35_joint_means | 24 / 8 | 51 | 0.40 | 0.39 | 0 | PASS |

## Method and limits

The runner used the existing constrained/free additive joint-law fitters, excess exponent 0.67, loss floor 1.0, 199 whole-width Rademacher bootstrap draws, 51 margins from 0.00 through 0.50, and seeds 2026123001–2026123003. Exactly two local worker processes used one numerical-library thread each; no graphics processors, language-model generation, or new training were used. Paid cost: $0.00.

[Per-margin outputs](out/margins.jsonl), [summary](out/summary.json), and [input/source manifest](out/manifest.json) retain all cases. Each stored compressed input array contains the loss, body parameters, token counts, and cluster labels. The source manifest records the original code/data hashes and Python, NumPy, and SciPy versions.

These are audit-specific thresholds, not replacements for previously published values: the new seeds and 199-draw budget differ from some earlier runs. For example, the own-data threshold here is 0.40, versus the earlier 0.44; neither is a validated 95% exclusion. There is no new scientific discovery test or familywise-confidence claim. The gate is an exact numerical property on these three grids, with no population uncertainty attached; untested grids and optimizer settings remain outside scope. No raw observations or earlier summaries were edited.

## Phase ledger

| Phase | Completed / target | Status |
|---|---:|---|
| Plan committed before bootstrap evaluation | 1/1 | DONE |
| Full-grid margin evaluations | 153/153 | DONE |
| Independent acceptance-set checks | 3/3 | DONE |

**TLDR-end:** [dark-matter: Experiment 37] All 3/3 complete-grid checks pass; numerical binary search did not cause an unsafe threshold on these cases. Statistical undercoverage remains unresolved.
