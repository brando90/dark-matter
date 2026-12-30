# Experiment 39: paper-wide multiplicity audit of main-body p-values

**Start:** 12-30-2026. **Status:** COMPLETE. **Pre-registration:** [`PREREG.md`](PREREG.md), committed at `bdd2b0c` before any code.

## Hypothesis

The paper corrects for multiple comparisons only inside each experiment. A reviewer can ask which significance claims survive a correction over every p-value in the main text. `H39-1`: the three headline tests survive paper-wide Holm. `H39-2`: at least one claimed-significant result does not.

## Method

`run_exp39.py` reads the frozen manuscript blob at `22ee157` and extracts every reported p-value (`p`, `p_{\mathrm{Holm}}`, `p_{\mathrm{tol}}`, `p_{\mathrm{TOST}}`) in the abstract and Sections 1–8 using a fixed regex. It deduplicates by subscript class and value, then applies Holm (alpha 0.05) and Benjamini–Yekutieli (q 0.05) across the whole family. `posthoc_sensitivity.py` is a labeled post-hoc check that merges raw/adjusted pairs of the same test and adds list-continuation values.

## Result

**7/18** entries below 0.05 survive paper-wide Holm over the 40 distinct entries matching the pre-registered syntax (8/18 BY). `H39-1` NOT SUPPORTED: the pre-registered target, the within-family `p_Holm = 0.0020`, fails, although the same test's raw `p = 0.000488` survives. `H39-2` SUPPORTED (11/18 fail, including the TOST equivalence). The post-hoc sensitivity, expanded after Light QA, gives the same seven survivors (7/19). Full tables: [`results.md`](results.md).

## Files

- `run_exp39.py`: pre-registered extraction and corrections. Writes `out/summary.json`, `out/pvalues.csv`, `out/thresholds.csv`.
- `posthoc_sensitivity.py`: POST-HOC sensitivity. Writes `out/posthoc_sensitivity.json`.
- `verify_exp39.py`: 10 deterministic checks. `test_exp39.py`: parser and correction unit tests.
