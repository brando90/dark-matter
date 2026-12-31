# Experiment 41 Light QA • 12-30-2026

[Review record](https://github.com/brando90/dark-matter/blob/main/experiments/41_large_width_count_and_fresh_tokens_start_30Dec2026/qa/RECONCILIATION.md) · [Prompt](prompt.txt) · [Original review](claude_review.md) · [Results](../results.md)

**As of 12-30-2026.** Stanford Claude Opus 5.5 reviewed [3d13331](https://github.com/brando90/dark-matter/commit/3d13331ae753d09249faff6cd5cad7acda2ce3f9). Light QA used **1 model, 1 stage**. The reviewer read sources and outputs and checked arithmetic by hand. Codex performed the Git comparisons, deterministic checks and fixes below. The reviewer found one medium and ten low issues, with no blocking issues. None changed a registered test or decision.

## Findings and resolution

1. **Forecast interpretation (medium).** Appendix D now says precisely which count gave smaller errors on the four targets. A positive inverse power has nonnegative second derivative in log size. Adding such terms cannot reproduce renewed steepening. Overprediction alone does not imply that shape constraint was violated. We separated this descriptive observation from the ten-width control failure.
2. The four mean fresh-data gains rise from 0.0151 to 0.0213 nats. Added that observation and its implications for the common-shift assumption. No test for a trend was added.
3. Removed the ambiguous Holm-only success sentence. H41a failed both the raw threshold and the control.
4. Named Experiment 36 as the earlier equivalence result in the historical Experiment 39 audit. Experiment 41 is a different family.
5. Documented variation caused by rounding batch sizes and possible distortion of the fit in the README files, results, Appendix D and technical report.
6. [47bcf56](https://github.com/brando90/dark-matter/commit/47bcf56) limits rounding tolerance to binomial interval endpoints where two SciPy versions differed. Counts, decisions and p-values remain exact. The verifier now recomputes residual sums and likelihood ratios directly from coefficients in raw units. Both checks use the same optimizer. The sign enumeration is a separate implementation.
7. Kept the registered descriptive interval. Four pairs per width may understate uncertainty. We do not attach a data-specific coverage correction to it.
8. Stopped tracking four old in-source build products and ignored their paths. Local copies were preserved. A clean build using only source, bibliography, styles, figures and the Makefile reproduced the extracted text of both manuscripts exactly.
9. Added [training source hashes](../out/training_sources.json) reconstructed from the pre-launch commit and checked against current files. These complement the original runtime checks for data and the imported trainer. They are retrospective Git hashes, not new runtime measurements.
10. The GitHub project and technical report contain identifiers and must stay separate from anonymous submission materials. Checks covered both papers, PDF metadata, hyperlink targets and source files. No submission was made.
11. The two historical ranges describe distinct simulations. The abstract now names Experiment 36A (86.5–89.0%) and the introduction names Experiment 38 Arm 0 (86.5–90.0%). Both ranges agree with [Experiment 38](../../38_test_inversion_coverage_diagnosis_and_repair_start_30Dec2026/results.md).

## Deterministic checks after review

- The frozen plan is byte-identical to b0276e4. The 41 raw files and recorded numerical summary are unchanged from 69b4321. Both tested Python environments reproduced the registered decisions and every p-value.
- 50 pytest cases passed across Experiments 17, 24, 25, 27, 36, 38, 39, 40 and 41. Three NumPy deprecation warnings remain. Script-style legacy checks run separately because Experiment 16 exits during pytest collection. Its existing golden check failed on Apple silicon but matched all 107 entries on Linux x86-64. The Mac comparison against the older fitter matched 38/38. See [execution details](../CKPT_exp41.md).
- Replayed 40 starts, 56 scores, 16 paired differences, 3,999 simulated ladders and both 65,536-pattern tails. Checked signed errors, both forecast root mean square errors and multiplicity.
- The manuscript verifier checked 150 numeric tokens, 35 contextual claims and seven deliberate corruptions. The eight-page main text ends with the disclosure. References start on page 9. The paper, extended version and technical report have 12, 13 and 42 pages. All fonts are embedded. No overfull boxes, undefined references or known identifiers in either manuscript. The TeX logs retain 25, 25 and 86 underfull warnings, respectively, and hyperref warnings.
