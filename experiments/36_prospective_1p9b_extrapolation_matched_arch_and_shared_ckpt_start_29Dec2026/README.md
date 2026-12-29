# Experiment 36: Realistic Correlated-Branch Calibration, Prospective Billion-Scale (`1.40B` / `1.90B`) Extrapolation, Shared-Checkpoint Data Repetition, and Matched Dense-vs-Causal-Conv Interaction

**Project goal link:** Tests whether non-embedding accounting ($c=0$), asymmetric hyperparameter mistuning ($M_{\mathrm{asym}}$), and single-term additive Chinchilla scaling laws extrapolate accurately to genuinely unseen larger models up to `1.40B` (OpenLM across `RefinedWeb`, `C4`, `RedPajama`) and `1.90B` (StripedHyena non-Transformer IsoFLOP ladder), validates wild-cluster LRT and unanchored bounds under realistic heteroskedastic correlated-branch covariance (`n_rep = 200`), and executes `120` prospective uniform-GPU endpoints (`36` shared-checkpoint fixed-warmup data-repetition endpoints + `84` matched `7`-width `dense`-vs-`causal_conv` runs).

## Hypothesis, Method, and Files

- **Pre-registration (frozen on `origin/main` before execution):** [PREREG.md](PREREG.md) (includes anonymous AsPredicted/OSF draft & ICML 2027 p-hacking form answer per Scientific Rigor 12).
- **Live results ledger:** [results.md](results.md)
- **Scripts:**
  - `run_exp36_part_a_b.py` — Pillar 36A (`n_rep = 200` empirical correlated-branch + heteroskedastic calibration) & Pillar 36B (OpenLM `11M -> 1.40B` across 3 corpora, StripedHyena `104M -> 1.90B`, `E5` Phase-1 $\to$ Phase-2, and Porian `w <= 480 -> disjoint tuned w in {640, 832}`).
  - `train_exp36_gpu.py` — Pillar 36C uniform-GPU trainer (`Apple M1 Max MPS`, PyTorch `2.7.0`, `bfloat16`, `36` shared-checkpoint fixed-warmup endpoints + `84` matched `7`-width exact-cubic `dense`-vs-`causal_conv` runs).
  - `run_exp36_analysis.py` — Full deterministic analysis, Holm--Bonferroni corrections, and JSON summary generator (`out/summary.json`).
  - `test_exp36.py` — `pytest` verification suite checking all invariants, device uniformity, parameter-count identities, nesting, and `results.md` consistency.
