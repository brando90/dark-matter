# Pre-Registration: Experiment 39 — Paper-Wide Multiplicity Audit of Every Main-Body p-Value (12-30-2026)

## 1. Status and provenance

- Written and committed to `origin/main` **before** the extraction script exists and before any paper-wide correction is computed (ICML 2027 Scientific Rigor 12).
- Input is frozen: `latex/icml2027_dark_matter/00_main_icml2027.tex` at commit `22ee157` (the post-Wave-3 Light QA manuscript). The script must read that exact blob with `git show 22ee157:latex/icml2027_dark_matter/00_main_icml2027.tex`, not the working-tree file, so later manuscript edits cannot change the inputs.
- What was already visible: every p-value in the manuscript is a published number, and the author of this file has read the manuscript. What is not yet known: how many p-values the mechanical rule extracts (the family size `M`), and which reported p-values survive a paper-wide correction. Nothing below depends on new training, sampling, or model calls. Cost `$0.00`, local CPU only.
- Reviewer objection tested: "The paper reports many p-values from 38 analyses, with Holm correction only inside each experiment's own family. Which significance claims survive a correction over the whole paper?"

## 2. Frozen extraction rule

1. **Main body.** Lines from `\begin{abstract}` through the line before `\section*{Impact Statement}` (abstract, Sections 1–8, figure and table captions inside them). Appendices, the Impact Statement and the AI disclosure are excluded.
2. **Pattern.** A reported p-value is a math-mode token `p` with an optional subscript (`p_{...}` or `p_x`), followed by `=` (or `\approx`), followed by a number written as a decimal (`0.0180`, `1.000`), as scientific LaTeX (`1.21\times 10^{-4}`, `1.21 \times 10^{-4}`), or as `1.21e-4`. Tokens with `<`, `\le`, `>`, `\ge` are **thresholds or bounds, not reported values**; they are counted and listed separately, never entered into the family.
3. **Subscript class.** The subscript is normalized to one of: `raw` (no subscript, `\mathrm{raw}`), `holm` (`\mathrm{Holm}` or `\mathrm{holm}`), `tol` (`\mathrm{tol}`), or `other` (anything else, kept verbatim).
4. **Deduplication (primary family).** Two occurrences are the same test if they share the subscript class and the exact numeric value after parsing. The primary family is the set of distinct `(class, value)` pairs. Size `M_primary`.
5. **No-deduplication sensitivity family.** Every occurrence is its own test. Size `M_all >= M_primary`.
6. **Values used as given.** When the manuscript reports only a within-experiment Holm-adjusted value, that adjusted value enters the paper-wide family as is. Because a Holm-adjusted p-value is never smaller than its raw value, this choice can only make the paper-wide correction more conservative, so familywise error control is preserved.

## 3. Pre-registered analyses

- **Paper-wide Holm–Bonferroni** (familywise error rate, any dependence) at `alpha = 0.05` over the primary family.
- **Paper-wide Benjamini–Yekutieli** (false discovery rate under arbitrary dependence) at `q = 0.05` over the primary family.
- **Sensitivity:** both corrections over the no-deduplication family `M_all`.
- **Claimed-significant set `S`:** the distinct primary-family entries with reported value `< 0.05`. These are the claims a reader could take as statistically established.

## 4. Hypotheses and decision rules

- **H39-1 (headline robustness).** The three test results the manuscript leans on hardest survive paper-wide Holm at `alpha = 0.05` in the primary family: (a) the Experiment 36C-1 repeated-step effect, `p_Holm = 0.0020`; (b) the Experiment 38 Wilcoxon smallest-width residual test, `p_Holm = 1.25e-18`; (c) the Experiment 38 McNemar paired false-rejection reduction, `p_Holm = 1.21e-4`. Decision: SUPPORTED only if all three survive; otherwise NOT SUPPORTED, and each failing one is named.
- **H39-2 (fragile claims exist).** At least one member of `S` fails paper-wide Holm in the primary family. Predicted: SUPPORTED, with the Experiment 36C-1 equivalence test (`p_Holm = 0.0180`) among the failures. Decision: SUPPORTED if `>= 1` member of `S` fails; the exact count `k / |S|` is reported either way.
- No other hypotheses. No multiple-comparison correction is applied across H39-1 and H39-2 because both are deterministic counts on fixed inputs, not new tests.

## 5. Locked reporting rule

- Report `M_primary`, `M_all`, `|S|`, the number of `S` surviving Holm and BY in both families, and the full per-entry table (`out/pvalues.csv`, `out/summary.json`).
- **Manuscript change, fixed now:** add one sentence to the Discussion/Limitations section of the ICML 2027 manuscript giving the paper-wide Holm survival count `k / |S|` over `M_primary` main-body p-values, and naming every member of `S` that fails. If all of `S` survives, say so. No other manuscript claim changes because of this audit.
- Negative or mixed outcomes are reported with the same prominence as positive ones.

## 6. Tests and verification

- `test_exp39.py` (pytest) checks the parser on fixed strings (decimal, scientific, `e`-notation, subscripts, thresholds excluded) and the Holm and BY implementations against hand-computed examples, plus `statsmodels.stats.multitest.multipletests` when installed.
- `verify_exp39.py` recomputes `summary.json` from `pvalues.csv` and checks that the input blob hash matches `22ee157`.

## 7. ICML 2027 p-hacking form answer (draft for this experiment)

> All p-values in the main text were audited post hoc for paper-wide multiplicity by a pre-registered deterministic rule (Experiment 39, frozen before computation). Within-experiment Holm correction was pre-specified for the prospectively registered Experiments 34–38. We report which claims remain significant after a Holm correction over every main-text p-value and flag the rest as not robust to paper-wide correction. Earlier analyses (Experiments 01–33) were exploratory and are labeled as such.

## 8. Ready-to-paste anonymous OSF / AsPredicted draft

- **Hypothesis:** Within-experiment Holm correction leaves some main-text significance claims that do not survive a Holm correction over all main-text p-values; the three headline tests survive.
- **Dependent variable:** paper-wide Holm and Benjamini–Yekutieli rejection decisions for every reported main-text p-value.
- **Conditions:** primary (deduplicated by subscript class and value) and no-deduplication families.
- **Analyses:** Holm at 0.05; Benjamini–Yekutieli at 0.05.
- **Exclusions:** threshold and bound expressions (`<`, `\le`, `>`, `\ge`); appendices.
- **Sample size:** fixed by the frozen manuscript blob; no new data.
