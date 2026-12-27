# Experiment 33 Preregistration: Causal 2×2 Tokens-vs-Steps Separation (Against Quantitative Rivals) and Genuinely Non-Attention Architecture Family (Gated Causal Conv SSM)

- **Date:** 2026-12-27 (preregistered prior to launching any training)
- **Repository:** `brando90/dark-matter`
- **Hardware:** Single Apple Silicon GPU (PyTorch 2.7.0 MPS, `bfloat16` autocast, `ctx = 512`), byte-matched FineWeb-Edu `bpe8k` (`V = 8,192`) shards from the exact DM-4 corpus (`data_local_dm4/`).

## 1. Part 33A: Causal 2×2 Factorial Separating Tokens $D$ from Gradient Steps $S$ (8 Runs)
- **Model:** Dense SwiGLU Transformer (`w=128, d=4, bpe8k, untied`, `N_nonemb = 1,048,576`, `ctx = 512`, constant LR with matched `5%` linear warmup and $\sqrt{\text{bs} / 24}$ AdamW LR scaling).
- **2×2 Design (2 seeds `∈ {0, 1}` per cell = 8 runs, pseudorandomized execution order on exact same MPS GPU):**
  - Cell `(D=12 N0, S=1024)`: `D = 12.58M` tok, `bs = 24`, `lr = 0.0115`, `S = 1,024` steps
  - Cell `(D=36 N0, S=1024)`: `D = 37.75M` tok, `bs = 72`, `lr = 0.0115 * sqrt(3) = 0.0199`, `S = 1,024` steps (**SAME 1,024 steps, exact 3× tokens!**)
  - Cell `(D=12 N0, S=3072)`: `D = 12.58M` tok, `bs = 8`, `lr = 0.0115 / sqrt(3) = 0.00664`, `S = 3,072` steps (**SAME 12 N0 tokens, exact 3× steps!**)
  - Cell `(D=36 N0, S=3072)`: `D = 37.75M` tok, `bs = 24`, `lr = 0.0115`, `S = 3,072` steps
- **Preregistered Quantitative Rivals (`H33-A`):**
  1. **Rival 1 (Pure Chinchilla Token Law, Theorem 3):** Using E5's out-of-sample $(G=0.4253, \gamma=0.3844)$ with $D$ in $10^9$ reference tokens, predicts shift strictly along $D$ ($\Delta_{\text{Thm3}} = G[(D_{\text{high}}/10^9)^{-\gamma} - (D_{\text{low}}/10^9)^{-\gamma}]$) and $0$ shift along $S$.
  2. **Rival 2 (Pure Step Law $K S^{-\gamma}$):** Predicts $0$ shift along $D$ at fixed $S$ and $\Delta_{\text{Thm3}}$ along $S$ at fixed $D$.
  3. **Rival 3 (Additive $(D, S)$ Variance Decomposition):** Reports exact pure-token main effect $\bar{\Delta}_D$ (at fixed $S$), pure-step main effect $\bar{\Delta}_S$ (at fixed $D$), interaction $\Delta_{D\times S}$, and % of total `(36 N0, 3072) - (12 N0, 1024)` shift attributable to tokens vs. steps (with 2-seed SEs).

## 2. Part 33B: Genuinely Non-Attention Second Architecture Family — Gated Multi-Scale Causal Conv SSM (`ssm_model.py`, 8 Runs)
- **Architecture:** `NonAttentionSSMLM` — replaces EVERY multi-head self-attention block with a gated multi-scale causal depthwise convolution mixer (kernels `k=7`, dilations `1, 4, 16`, **zero $Q K^T$ self-attention**), paired with SwiGLU FFN.
- **Grid (4 widths × 2 tying modes = 8 runs, `bpe8k` `V = 8,192`, `seed = 0`, `ctx = 512`, matched $D = 15 N_{\text{nonemb}}$ with `bs` chosen so every width runs `>= 1,000` steps):**
  - `(w=96, d=3)`, `(w=128, d=4)`, `(w=160, d=5)`, `(w=192, d=5)` × `{tied, untied}` (`N_emb` doubles from `0.79M -> 1.57M` [`200%` of `N_nonemb` at `w=96`] up to `1.57M -> 3.15M` [`114%` of `N_nonemb` at `w=192`]).
- **Preregistered Hypothesis `H33-B`:**
  1. With 4 widths (8 runs), even 3-parameter free-$E$ fits have positive DOF (`>= 1` DOF on width means).
  2. Evaluate per-width & mean `L_untied - L_tied`, pooled 1D RMSE (free-$E$ and fixed-$E=1.8$), and **strictly out-of-sample cross-tie RMSE** (train on `tied`, predict `untied`, and vice versa) across **`c = 0.0`, `c = 0.04` (live alternative!), and `c = 1.0`**.
