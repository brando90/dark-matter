# Experiment 22 (12-01-2026): E5 phase 1 across token budgets and cooldowns: is the embedding weight c near zero and invariant, and is the annealed joint surface clean at the small end?

As of 12-01-2026. Folder name fixed by the request: `22_e5_phase1_multibudget_cooldown_c_invariance_start_01Dec2026`.

**Who ran it:** Claude Code (harness), model `claude-opus-5-5` (Opus 5.5), default effort, on host `skampere1` (Linux, Python CPU fits, `OPENBLAS_NUM_THREADS=1`, 6 worker processes). Every number in this folder comes from executed Python CPU fits of the committed raw files, not from a model reading them. Results: [results.md](results.md).

## Why this matters for dark matter
Dark matter here means why the tiniest models sit off the scaling curve and what puts them back. Folder 11 (E5) trained 92 phase-1 runs on Sherlock (458 evaluations, `../11_e5_embedding_ladder_runs/raw/phase1`), but its `analyze.py` used only `const@20` and `cool@20`, with `c >= 0`, and fitted one pooled `c` (QA report `../qa_astra_11-30-2026/g5.md`, finding M10: per-width `c` was promised and never run). At D/N = 20 the paired untied minus tied loss `T0` is positive at 32k and 50k vocabularies (untied embeddings made the loss worse). If `c` in `N_c = N_nonemb + c N_emb` drifts with body width or token budget, then a single fixed-`c` curve cannot hold tiny models.

## Pre-registered question and pass/fail rule (fixed in the request before any fit)
Across phase 1 (widths 128, 160, 224, 288, 320; `N_nonemb` 1.05M to 12.53M; vocabularies 8,192 / 32,768 / 50,432; tied and untied), is `c` near zero and invariant across width, token budget (`tpp` 2.5, 5, 10, 20) and schedule (`const` vs `cool`), and does the 90-point annealed `cool@{5,10,20}` `(N_c, D)` surface follow one additive joint law with no fast second N term?

`PASS (NEAR-ZERO INVARIANT EMBEDDING WEIGHT + CLEAN SMALL-END JOINT SURFACE)` iff all four checks hold:
1. M1 `y = E_g + A n_c^-alpha` with `c` profiled on `[-0.07, 1.5]` step 0.005 plus bounded refinement (`c > -0.081`, so `n_c > 0` everywhere): on every one of the 7 slices (`const@2.5, 5, 10, 20`; `cool@5, 10, 20`) the 95% profile set lies inside `[-0.07, 0.10]` and excludes 0.5 and 1.0. Gate first: `const@20` on `[0, 3]` reproduces folder 11's `M1 c = 0.016594`, `RSS = 0.00953` to 1e-9.
2. Per-width `c_w` (k = 10) vs shared `c` (k = 6), nested bootstrap LRT (B = 500) on `const@20` and `cool@20`: `p > 0.05` and `dBIC = BIC(shared) - BIC(per-width) <= 0` on both.
3. On `cool@{5,10,20}` (each slice its own `E_g`, `A`, `alpha`): shared `c` vs per-budget `c_r`, `dBIC <= 0`. The const slices are reported descriptively (they are points on the same trajectories).
4. On the 90 `cool@{5,10,20}` points, additive `M1_joint: y = E_g + A n_c^-alpha + B d^-beta` vs `M2_joint = M1_joint + C n_c^-gamma`, `gamma >= alpha + 0.15`, nested bootstrap LRT (B = 500), `c` fixed at 0.016594 (primary; c re-profiled is secondary): `p > 0.05`. `d` = NeoX reference tokens in billions, `(eval["bytes"] / meta["bpt_ref"]) / 1e9`.

Otherwise `FAIL`, naming the check that broke. Descriptive: paired `T0` on all 7 slices and the tying-only `c_tie(vocab, slice)`.

## Controls (run before any real verdict was formed; `controls.py`)
- 40 synthetic phase-1 datasets with constant `c = 0.016`, per-seed Gaussian noise sd 0.006 (const slices are means of 3 seeds, cool slices seed 0 only): the width LRTs (on `const@20` and on `cool@20`) and the budget LRTs (cool and const designs) must reject in at most 6 of 40.
- 40 with planted width drift `c_w = 0.20, 0.12, 0.05, 0.02, 0.00` and 40 with budget drift (`-0.08` at tpp 2.5 to `+0.02` at tpp 20, linear in log2 tpp: `-0.0467` at 5, `-0.0133` at 10): detected in at least 32 of 40.
- 40 null and 40 planted (`+0.15` nat fast N term, `C n_c^-1.4`, averaging 0.15 nats over the six w128 configurations; exponent 1.4 as folder 19) on the 90-point cool joint grid: at most 6 of 40 false detections and at least 32 of 40 detections.
- B = 300 per control dataset; reject iff p <= 0.05. A failed control marks its test `UNRESOLVED (control failed)`.
- Synthetic laws are the real slices' M1 fits at `c = 0.016` (and the real M1_joint fit at `c = 0.016594`), so controls sit on the real design.

## Method details (choices the request left open, fixed before the real tests ran)
- Points: per slice one value per configuration (30): seed mean of the 3 seeds for `const` slices, seed 0 for `cool` slices (only seed 0 has cooldown branches). Main design only (body LR x1, NeoX/own-BPE 8k/32k and NeoX 50k; the two own-BPE-50k control runs are excluded). All 30 configurations have 3 const seeds and 1 cool seed.
- Check 1 uses folder 11's own M1 fitter (`fitlib`'s 400-point alpha grid, bounded alpha refinement, a fit with a negative `E_g` or `A` is inadmissible), copied into `common.py`. The 95% set is read on the 0.005 grid plus the refined minimum and a 0.0005-step local grid within +-0.02 of it (added after a synthetic test showed a set narrower than one grid step could otherwise be empty); if a set runs into the lower grid end, extra points at -0.08 to -0.0725 decide whether it extends below -0.07 (then it is not inside the box).
- LRTs: statistic `T = n ln(RSS_null / RSS_alt)`; parametric bootstrap from the fitted null with independent Gaussian noise of sd `sqrt(RSS_null / (n - k_null))`; both models refitted on every draw by variable projection (`scipy.optimize.least_squares` on exponents and `c`, linear coefficients by least squares with a non-negative fallback); `p = (1 + #{T* >= T}) / (B + 1)`. Starts: shared `c` from 6 values in `[-0.05, 1]` (observed) or the generating fit plus `c = 0` and `0.5` (draws); per-width from the shared fit, all 0 and all 0.5; per-budget from the shared fit, 0 and 0.5; M2_joint from the M1_joint fit with `delta = gamma - alpha - 0.15` in {0.3, 1.5, 3.5}, `delta <= 4`. `c` bounds `[-0.081, 1.5]`; exponents `[0.005, 2.5]`.
- k counts: width 6 vs 10 (30 points); budget cool 16 vs 18 (90 points), const 21 vs 24 (120 points); joint 7 vs 9 with `c` fixed, 8 vs 10 re-profiled (90 points).
- `c_tie(vocab, slice)`: untying adds `V w` parameters, so `T0 ~ s(w) V w c_tie` with `s(w) = dL/dN_nonemb`, the local slope of a one-term fit of the **tied** ladder of that vocabulary over the 5 widths (`n = N_nonemb / 1e6`); `c_tie = sum(T0 x) / sum(x^2)`, `x = s V w`. Within one vocabulary and width the intercept `E_g` cancels. Const slices get a t-interval over the 3 seeds' estimates (slope held fixed). `verify_estimators.py` checks its recovery on synthetic data (biased toward 0 when `c` is large; see results.md).

## Files
- `common.py` (loading, the copied M1 fitter, the fast fitter), `lrt.py` (the three tests, synthetic data), `controls.py`, `real.py`, `verify_estimators.py`, `report_numbers.py` -> `results/report_numbers.txt`, `check_results_md.py` (exit 0 required).
- `results/`: `controls.csv`, `controls_summary.json`, `controls_timing.json`, `reproduction.json`, `check1_summary.json`, `check1_profiles.csv`, `check2_width.json`, `check3_budget.json`, `check4_joint.json`, `t0_all_slices.csv`, `c_tie.csv`, `c_tie_per_width.csv`, `estimator_checks.json`, `verdict.json`, `run_environment.json` (versions, host, workers, CPU and wall seconds, SHA-256 of the 92-file input manifest; no environment variables or keys). `logs/`: run logs.

## Reproduce
```bash
cd experiments/22_e5_phase1_multibudget_cooldown_c_invariance_start_01Dec2026
export OPENBLAS_NUM_THREADS=1
python3 controls.py --n 40 --B 300 --workers 6      # controls first
python3 real.py --B 500 --workers 6                 # reads results/controls_summary.json
python3 verify_estimators.py
python3 report_numbers.py && python3 -I check_results_md.py
```
Read-only inputs: `../11_e5_embedding_ladder_runs/raw/phase1/**/result.json` and `../11_e5_embedding_ladder_runs/out/phase1/analysis.json`; folder 11's `analyze.py` and `../dm2_real_ladders/fitlib.py` are imported with bytecode writing disabled, so nothing is written outside this folder.

## Result
**FAIL (check 1: FAIL, 2: FAIL, 4: FAIL)**; check 3 passes. All five controls passed first: null rejections 0 to 3 of 40, planted detections 40 of 40. c is near zero on 6 of 7 slices (95% sets inside [-0.0232, +0.0315]); const@2.5's set reaches +0.1232 under a degenerate M1 fit. Per-width fits of M1 push c from +0.0110 (w128) to -0.0765 (w320) on const@20 (p 0.0160, dBIC +5.43), and from +0.0112 to -0.0570 on cool@20 (p 0.0359, dBIC +0.22). No per-budget drift detected on the annealed slices (dBIC -2.27, p 0.0758). The annealed joint surface rejects the one-slope law (p 0.0040, dBIC -1.72) through a bound-pinned, degenerate fast term (gamma 4.19). Real residuals are about 6 times the seed noise, so misfit of the law, not only a change in c, can drive checks 2 and 4. Details: [results.md](results.md).

TLDR-end: [dark-matter: exp 22] Pre-registered FAIL on checks 1, 2 and 4: c is near zero but per-width M1 fits drift negative with body width (possibly body curvature; M1 residuals are about 6 times seed noise), and the annealed joint surface is not clean; controls passed; Claude Code, `claude-opus-5-5`, CPU on skampere1.
