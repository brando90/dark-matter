# Full-grid inversion audit: frozen plan — 12-30-2026

## Status and question

Written before this audit's bootstrap evaluations. Existing outcomes and the Experiment 36 coverage failure are already known. This is a prospectively specified numerical audit of existing data, not a blinded replication or an external registration.

Does the binary-search inversion in `experiments/32_unanchored_test_inversion_equivalence_start_27Dec2026/run_exp32.py` return a threshold below any non-rejected margin on the complete declared grid? Such a result would invalidate its interpretation as the upper edge of that grid's acceptance set, independently of the already observed statistical undercoverage.

## Frozen inputs and methods

- Three cases, all at non-embedding counts: Porian RefinedWeb tuned surface (`rw`), Porian OpenWebText2 tuned surface (`owt2`), and the Experiment 35 eight-width, three-budget surface averaged over its five seeds. Use the existing `load_porian_ts` loader and all available declared cells; no trimming or outcome-dependent selection.
- Source data: `data/data_resolving_discrepancies/experiment_results.pickle.xz` through the existing allow-list loader; all 40 `experiments/35_deconfounded_matched_dn_const_steps_ladder_start_28Dec2026/raw/*/result.json` records.
- Preserve the additive one-term plus fast-term joint law, original constrained/free fitters, original optimization settings, and original whole-width Rademacher wild bootstrap. Slow exponent and token exponent remain free as in the source implementation. Excess fast exponent `delta=0.67`; irreducible-loss lower bound `E_min=1.0`.
- Evaluate every margin `delta0 = k/100` for integer `k=0,...,50`: exactly 51 per case and 153 total. Bootstrap draws `B=199` per margin, fixed seed `2026123001 + case_index` for case indices 0, 1, 2 in the order above. The same bootstrap seed is used at all margins within a case. Original decision rule: `p < 0.05`, with `(ge+1)/(B+1)` p-values.
- Feed the cached full-grid results to the unmodified binary-search helper. Report its threshold, the first rejected margin, the largest non-rejected margin, the first grid point above the last non-rejection (or right censoring), and all reject-to-accept transitions.
- Save every per-margin p-value, decision, observed statistic, fitted fast amplitude, elapsed time, input arrays, source hashes, software versions, and final summary. No silent retries with changed seeds, no stopping after a favorable case, no replacing the old results.

## Decision criterion and statistical interpretation

Primary numerical gate: all three cases must have no non-rejected grid margin strictly above the returned finite binary-search threshold. A right-censored return passes this numerical property. Also report whether every case has a single acceptance prefix; any rejected margin followed by a non-rejected margin is a failure of the binary-search monotonicity assumption, even if the primary threshold happens to be conservative.

These are deterministic completeness and order checks, not a new test that a scientific effect exists. The 153 nominal margin p-values define the existing inversion procedure; they are not 153 discoveries. No multiple-comparison correction is used for the numerical gate. Do not claim familywise confidence, 95% calibration, a repaired confidence interval, or absence of a fast term from a pass. The earlier 86.5–89.0% coverage failure remains unchanged. Report every case regardless of outcome.

## Model, inference, prompts, budget, and stopping

No language model generation, judge, prompt, temperature, top-p, or decoding is used. Model variants are the constrained and free additive fitters specified above. Python 3.11 with the existing NumPy/SciPy stack; local central processing unit only, at most two worker processes and one numerical-library thread each. No graphics processors, new training, or paid application-programming-interface calls. New paid cost: $0.00. Target runtime below 30 minutes; if exceeded, preserve all progress and report incomplete without changing the grid, draws, or gate.

## Ready-to-paste anonymous OSF / AsPredicted draft

Title: Numerical audit of grid inversion for additive neural scaling laws.
Question: Does binary search omit accepted margins when inverting a bootstrap profile test?
Existing data: Two public tuned language-model scaling surfaces and one controlled eight-width, three-budget surface. Outcomes were already inspected in earlier analyses.
Analysis: Evaluate 51 fixed margins from 0.00 through 0.50 on each surface using 199 width-cluster Rademacher bootstrap draws, a fixed excess exponent of 0.67, and an irreducible-loss floor of 1.0. Use fixed case seeds 2026123001–2026123003. Compare the binary-search return against the complete acceptance set. Report all three cases, every margin, all reversals, and right censoring.
Decision: The numerical gate passes only if no accepted margin lies above a finite binary return; monotonicity is assessed separately. This audit does not establish statistical coverage or a scientific effect. No multiplicity correction is needed for its deterministic property check.
Exclusions: None beyond the existing public-data loader's fixed selection. No new model training or language-model-generated labels.
Registration status: Draft only; no anonymous external registration URL has been deposited or verified. Any later deposit must disclose that timing.

## Accurate ICML 2027 submission-form answer

Yes: the paper includes statistical analyses using newly trained model outcomes and synthetic/simulated bootstrap and calibration data. The repository holds prospectively committed plans for the recent experiments, including this audit, while earlier analyses include exploratory work. An anonymous external pre-registration URL is not currently verified; the optional field must remain blank unless such a registration is actually available. This numerical audit is planned after the earlier data and coverage results were known.
