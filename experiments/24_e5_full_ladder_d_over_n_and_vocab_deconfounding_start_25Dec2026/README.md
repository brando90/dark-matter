# Experiment 24: Full E5 Ladder Deconfounding (`D / N_nonemb`, Cross-Vocab Scale Gap, and Body-Curvature-Free `c_w`)

As of 12-25-2026.

**Project goal link:** Tests why the 102-run controlled E5 embedding-width factorial (`experiments/11_e5_embedding_ladder_runs/`) returned an `undetermined` verdict (with `c` shifting `0.016 -> 0.039 -> 0.160`, reverse-ladder `P3 = -0.082 nats`, and Exp 22 per-width `c_w` drift), and determines whether off-curve small-model behavior is driven by `D / N_nonemb` overtraining, cross-vocabulary scale-dependent efficiency, or true embedding-parameter compute.

## Design

- **Inputs (read-only):** All 102 completed E5 Sherlock L40S runs (`92` Phase 1 + `10` Phase 2, `528` evals across 10 body widths `w128..w704`, 3 vocabularies `8k/32k/50k`, `tied`/`untied`, `const@{2.5,5,10,20}` and `cool@{5,10,20}`).
- **Protocol:** `PREREG.md` committed and pushed before any real-data fit. Synthetic controls (at both seed SD `0.006` and realistic residual SD `0.025–0.038`) run and pass before real fits.
- **Scripts:**
  - `lib24.py`: data loading, additive joint `(N_eff, D)` NNLS/variable-projection fitter, single-arm ladders, cross-vocab `M_AV` / `M_alphaV` comparators, and body-curvature-free per-width `c_w` estimator.
  - `run_controls.py`: preregistered null and planted controls (seed SD and real-residual SD).
  - `run_real.py`: real-data analysis on all 102 E5 runs.
  - `test_lib24.py`: unit tests for data loader, solver invariants, and synthetic noiseless recovery.
  - `check_results_md.py`: verifies every table number in `results.md` against `results/summary.json`.
