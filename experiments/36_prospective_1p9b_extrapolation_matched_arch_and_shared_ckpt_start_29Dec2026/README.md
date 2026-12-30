# Experiment 36: Realistic Correlated-Branch Calibration, Prospective Billion-Scale (`1.40B` / `1.90B`) Extrapolation, Shared-Checkpoint Data Repetition, and Matched Dense-vs-Causal-Conv Interaction

**Project goal link:** Tests whether non-embedding accounting ($c=0$), asymmetric hyperparameter mistuning ($M_{\mathrm{asym}}$), and single-term additive Chinchilla scaling laws extrapolate accurately to genuinely unseen larger models up to `1.40B` (OpenLM across `RefinedWeb`, `C4`, `RedPajama`) and `1.90B` (StripedHyena non-Transformer IsoFLOP ladder), validates wild-cluster LRT and unanchored bounds under realistic heteroskedastic correlated-branch covariance (`n_rep = 200`), and executes `120` prospective uniform-device `bfloat16` neural pretraining endpoints (`36` shared-checkpoint fixed-warmup data-repetition endpoints + `84` matched `7`-width `dense`-vs-`causal_conv` runs).

## Hypothesis, Method, Result, and Files

- **Pre-registration (frozen on `origin/main` at commit `18b935f` prior to execution):** [PREREG.md](PREREG.md) (includes anonymous AsPredicted/OSF draft & ICML 2027 p-hacking form answer per Scientific Rigor 12).
- **Canonical results report:** [results.md](results.md) (`**Status:** COMPLETE`)
- **Committed outputs:** [out/part_a_b.json](out/part_a_b.json), [out/summary.json](out/summary.json), and all `12 + 84` raw run JSONs under `raw/part_c1/` and `raw/part_c2/` (uniform `AMD-EPYC-9565-AVX512-bfloat16` execution on `skampere3` logged under Rule 75 because all 44 SNAP GPUs + Sherlock GPUs were 100% occupied and local Mac host load was `689–752`).
- **Key verified outcomes:**
  1. **Pillar 36A (`n_rep = 200`):** Whole-width wild-cluster null LRTs hold nominal size (`6.5%` on `DGP-35` $3\times 3$ correlated branches vs. `22.0%` i.i.d.; `3.0%` on `DGP-Porian` heteroskedastic AR(1) $\rho=0.7$ vs. `12.5%` i.i.d.; `H36A-1` PASS), while profile-LRT test inversion achieves `86.5%–89.0%` empirical coverage vs. `74.5%–79.0%` i.i.d. (`H36A-2` partial/modest over-rejection disclosed).
  2. **Pillar 36B (`1.40B` OpenLM 3-corpus, `1.90B` StripedHyena, `E5`, Porian):** Zero 2-term dark-matter gain up to `1.40B` OpenLM (`0.0211` vs. `0.0211` at `1.40B`, LRT $p_{\mathrm{tol}} = 1.000$) and `1.90B` StripedHyena (`0.1239` vs. `0.1226`, $p_{\mathrm{Holm}} = 0.750$); Porian 2D TS (`w <= 384 -> w > 384`, `74` runs) favors 1-term $c=0$ over $c=1$ (`0.1176` vs. `0.1855`, $p_{\mathrm{Holm}} = 2.0\times 10^{-5}$), while sub-million-body (`>90%` embedding) single-vocabulary OpenLM favors 1-term $c=1$ (`0.0211` vs. `0.1115` at `1.40B`).
  3. **Pillar 36C-1 (`36` shared-checkpoint endpoints, fixed `100`-step warmup & `120`-step linear cooldown):** Extending $3\times$ on repeated $U = 12 N_0$ drops loss `-0.3864 [-0.4397, -0.3330]` nats (`12/12`, $p_{\mathrm{Holm}} = 0.00195$, `94.6%` share; `H36C-1a` PASS), while fresh $U = 36 N_0$ adds `-0.0221 [-0.0279, -0.0162]` nats (`12/12`) and passes TOST practical equivalence within $\pm 0.030$ nats (90% CI `[-0.0268, -0.0173]`, $p_{\mathrm{TOST}} = 0.00600, p_{\mathrm{Holm}} = 0.01801$; `H36C-1b` PASS).
  4. **Pillar 36C-2 (`84` matched `7`-width exact-cubic `dense`-vs-`causal_conv` runs):** Cross-tie $c=1$ fails `2.30x–7.37x` across both architectures (nested LOWO and unseen `d ∈ {7, 8}`); paired untying DiD is `-0.0652 [-0.1292, -0.0012]` nats (`17/21`, raw $p = 0.0307, p_{\mathrm{Holm}} = 0.0614$); continuous $\hat{c}_{\mathrm{dense}} = 0.0000$ vs. $\hat{c}_{\mathrm{conv}} = 0.0319$, with paired $\Delta \hat{c} = +0.0319$ CIs (`[-0.0083, +0.0477]` wild, `[-0.0106, +0.0299]` `128`-state cluster) straddling zero.
- **Reproduction & verification:**
  ```bash
  python experiments/36_prospective_1p9b_extrapolation_matched_arch_and_shared_ckpt_start_29Dec2026/run_exp36_part_a_b.py
  python experiments/36_prospective_1p9b_extrapolation_matched_arch_and_shared_ckpt_start_29Dec2026/train_exp36_gpu.py
  python experiments/36_prospective_1p9b_extrapolation_matched_arch_and_shared_ckpt_start_29Dec2026/run_exp36_analysis.py
  pytest experiments/36_prospective_1p9b_extrapolation_matched_arch_and_shared_ckpt_start_29Dec2026/test_exp36.py
  ```

Live dependency: the manuscript number verifier reads `out/summary.json`; retain this canonical folder.
