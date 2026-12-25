# Experiment 26: Scale-Robust LRT, Phase-2 Cross-Corpus Wild-Cluster Sensitivity, and Hypothesis 6 (RL Scaling)

As of 12-25-2026.

**Project goal link:** Closes the three remaining methodological gaps across `dark-matter`:
1. **Part 26A:** Fixes `py_src/two_term_lrt.py`'s multiplicative-noise over-rejection (`0.115` pooled / `0.175` wide-range in Exp 17) via a scale-robust log-space / wild-bootstrap LRT benchmarked on `600` additive + `600` log-normal null ladders and planted alternatives.
2. **Part 26B:** Re-evaluates Porian `rw`/`owt2` (`TS` & `BC`) and clean Chinchilla (`234` runs) across E5 Phase 2's full-ladder `c` range `{0.0, 0.0166, 0.0387, 0.0607, 1.0}` with whole-width cluster / wild-cluster bootstrap (addressing Exp 21 Caveat #2 where random-intercept RE estimated `0`) and bounded `E >= E_min` physical-floor sensitivity (addressing Exp 21's unphysical `E = 0` boundary).
3. **Part 26C:** Executes Hypothesis 6 (RL scaling) and Stage 1 of `anarres-organization/anarres#122` on the `32` released Qwen3 Base math RL trajectories (`1.7B, 4B, 8B, 14B` × 4 OpenR1-Math quadrants, read-only from `~/anarres/experiments/mathematics/environment-utility/`), comparing 1-term and 2-term power-law extrapolation (`1.7B–8B` -> held-out `14B`) against Anarres's `(rho, H)` predictor (`2.29`-pp RMSE baseline).
