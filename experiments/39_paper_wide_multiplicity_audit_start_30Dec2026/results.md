# Experiment 39 results: paper-wide multiplicity audit (12-30-2026)

**TLDR:** 7 of the 18 main-text p-value entries below 0.05 survive a Holm correction across the 40 distinct entries that match the pre-registered syntax (8/18 under Benjamini–Yekutieli). Some tests enter twice (raw and adjusted), so 18 is a count of entries, not of independent claims. `H39-1` (all three headline tests survive) is NOT SUPPORTED as pre-registered. `H39-2` (some claims are fragile) is SUPPORTED: 11/18 fail.

- Status: COMPLETE. Pre-registration `bdd2b0c` was committed before any extraction code existed.
- Input: frozen manuscript blob `22ee157:latex/icml2027_dark_matter/00_main_icml2027.tex`, main-body lines 41–362 (abstract through Discussion).
- Cost: `$0.00`. Local CPU only. No training, no model calls.
- Checks: `verify_exp39.py` 10/10 PASS (recomputes every output from the frozen blob; a corrupted `summary.json` fails it). `pytest test_exp39.py`: 6 passed, 1 skipped (statsmodels not installed; the Benjamini–Yekutieli implementation is cross-checked against `scipy.stats.false_discovery_control` instead).

## Pre-registered result (primary family, frozen rule)

| Quantity | Value |
|---|---|
| Reported p-value occurrences in main body | 47 |
| Threshold expressions (`<`, `\le`) excluded | 0 |
| Distinct `(subscript class, value)` entries, `M_primary` | 40 |
| Claimed-significant set `S` (value < 0.05) | 18 |
| `S` surviving paper-wide Holm, alpha 0.05 | **7/18** |
| `S` surviving paper-wide Benjamini–Yekutieli, q 0.05 | **8/18** |
| No-deduplication sensitivity (`M_all` = 47): Holm / BY | 8/20 and 9/20 |

Survivors (paper-wide Holm-adjusted value in brackets):

| Line | Test (manuscript context) | Reported | Paper-wide Holm |
|---:|---|---|---|
| 314 | Exp 38 Wilcoxon, minimum-width residual shrinkage | `p_Holm = 1.25e-18` | `5.0e-17` |
| 179 | Exact permutation, monotone trend on `const@20` | `p = 5.51e-7` | `2.1e-5` |
| 201 | Exp 34A path extension, 20/20 sign-flip | `p = 1.91e-6` | `7.3e-5` |
| 168 | Porian 2D, 18-trajectory `c=0` vs `c=1` | `p = 7.63e-6` | `2.8e-4` |
| 202 | Exp 34B untying, 15/15 pairs | `p = 6.10e-5` | `0.0022` |
| 314 | Exp 38 McNemar, paired false-rejection reduction | `p_Holm = 1.21e-4` | `0.0042` |
| 203 | Exp 36C-1 repeated-step effect (raw) | `p = 0.000488` | `0.0166` |

Fail paper-wide Holm (11): Exp 36C-1 repeated-step within-family `p_Holm = 0.0020` (adjusted `0.066`; BY keeps it), pooled `M_1` LRT at fitted `c ≈ 0.0165` `p = 0.0033` (it also rejects at `c = 0`, so it is not a `c=1` result), Porian 9-width `p = 0.00391`, `c=1` LRT inflation `p = 0.005`, TOST `p_TOST = 0.0060` and its `p_Holm = 0.0180`, E5 `cool@10,20` 10-model `p = 0.00781`, untying DiD `p = 0.0307`, 6-stream conv `p = 0.03125`, Porian `rw` rejection at `c = 0.0166` `p = 0.035`, single-arm `c=1` LRT `p = 0.0459`.

## Hypothesis verdicts

- **H39-1: NOT SUPPORTED.** (b) Wilcoxon and (c) McNemar survive. (a) The pre-registered target was the within-family value `p_Holm = 0.0020`, which fails (paper-wide adjusted `0.066`). The same test's raw `p = 0.000488` is also in the primary family and survives (adjusted `0.0166`). So the repeated-step effect holds under a paper-wide correction when entered once by its raw p-value. It fails only under the pre-registered choice to test its already-adjusted value.
- **H39-2: SUPPORTED.** 11 of 18 claimed-significant entries fail. As predicted, the fresh-token TOST equivalence (`p_Holm = 0.0180`) is among them.

## POST-HOC sensitivity (not pre-registered)

`posthoc_sensitivity.py`, written after the primary run, fixes two limits of the frozen rule found by inspecting `out/pvalues.csv`:

1. Three tests entered twice, once raw and once within-family adjusted: repeated-step `0.000488`/`0.0020`, TOST `0.0060`/`0.0180`, untying DiD `0.0307`/`0.0614`. The post-hoc family keeps only the raw value.
2. Four list-continuation values were missed: `0.647`, `0.0100`, `0.400`, `0.095`.
3. Found by Light QA: two untagged table p-values in Table 4's `c ≈ 0.04` column (`owt2` `.020`, `rw` `.015`) are added. Two compact table forms (`p\!=\!.750`, `p_{18}\!=\!7.6\mathrm{e}{-6}`) repeat tests already in the family and are not added.
4. Kept on purpose: the StripedHyena pair `0.750`/`1.000` is not merged, because the `(holm, 1.000)` key also stands for a different test at line 288.

Result: `M = 43`, `S = 19`, **7/19 survive Holm and 7/19 survive BY**, with the same seven survivors as the primary family. The single-arm `c=1` LRT `p = 0.0100` and the two table values fail. This sensitivity does not change any pre-registered verdict.

## Manuscript change (locked reporting rule)

One sentence was added to the Limitations paragraph of `latex/icml2027_dark_matter/00_main_icml2027.tex`. It gives `7/18` over the 40 entries matching the fixed syntax (8/18 BY), names the survivors, and names every failing entry. A ledger row for Experiment 39 was added to Appendix A. `make verify` passes: 145/145 tokens, 9 contextual bindings, 3 mutation traps, 0 anonymity leaks, 0 overfull boxes, 0 undefined references. Impact Statement and AI disclosure stay on page 8; References start on page 9.

## What this means for the paper

- Robust to paper-wide correction: the Exp 38 diagnosis, the Exp 34 path-extension and untying effects, the Porian 18-trajectory `c=0` vs `c=1` comparison, the monotone permutation trend, and the Exp 36C-1 repeated-step effect (by raw p).
- Not robust, within-experiment evidence only: the fresh-token ±0.030-nat equivalence claim, the `c=1` LRT "manufactured term" rejections (`p = 0.0459`, `0.005`; post hoc `0.0100`), the pooled fitted-`c` LRT rejection (`p = 0.0033`), the Porian 9-width and E5 10-model splits, and the untying DiD and 6-stream conv contrasts.
- Caveats: the 40 entries are not independent and some come from exploratory analyses. Holm controls familywise error under any dependence, so it is conservative here; BY gives the same picture (8/18). No correction fixes selective reporting: the audit only covers what the main text reports.

## Reproduce

```bash
source "$HOME/uv_envs/dark-matter2/bin/activate"
cd experiments/39_paper_wide_multiplicity_audit_start_30Dec2026
python run_exp39.py && python posthoc_sensitivity.py && python verify_exp39.py && python -m pytest -q test_exp39.py
```
