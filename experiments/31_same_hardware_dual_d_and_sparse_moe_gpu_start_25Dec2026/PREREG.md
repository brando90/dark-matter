# Experiment 31 Preregistration: Same-Hardware Randomized Dual-$D$ Intervention and Second Architecture Family (Sparse Mixture-of-Experts Transformer)

- **Date:** 2026-12-25 (preregistered prior to launching any GPU training)
- **Repository:** `brando90/dark-matter`
- **Hardware:** SNAP `mercury2` (idle NVIDIA RTX A4000 16 GB GPU 9, plus any other GPU with `< 1500 MiB` used; outputs on `/dfs/scratch0/brando9/exp31_round3/`).

## 1. Motivation

Round-2 opposite-family Area Chair review (`claude_final_rescore.md`) identified two concrete empirical limitations in our controlled GPU suite:
1. **Historical hardware control:** Experiment 29 compared `mercury2` A4000 runs ($D = 20 N_{\text{nonemb}}$) against historical Sherlock L40S E5 runs ($D = 20 N_{\text{ref}}$), rather than running both token-budget regimes in randomized order on the exact same GPU.
2. **Single architecture family:** All 142 prior controlled runs used dense SwiGLU Transformers. Testing whether non-embedding parameter accounting ($c=0$) and embedding-tying invariance generalize to a **second architecture family — Sparse Mixture-of-Experts (MoE) Transformers** (4 experts per layer, top-2 softmax routing, load-balancing auxiliary loss `0.01`) — directly tests architectural generality.

## 2. Exact Experimental Design (12 Runs Total)

### Part 31A: Same-Hardware Randomized Dual-$D$ Causal Intervention (6 Runs)
- **Architecture:** Exact `experiments/dm4_embedding_ladder/model.py` dense Transformer (`tie = untied`, `seed = 0`, `--no-cooldown`, constant LR with matched `5%` linear warmup `warmup_tokens = 0.05 * D_tokens`).
- **Pairs (3 pairs × 2 regimes = 6 runs, executed in pseudorandomized order on `mercury2` GPU 9):**
  1. `(w=128, d=4, bpe8k, untied)`: $D = 20 N_{\text{nonemb}}$ vs $D = 60 N_{\text{nonemb}}$ ($3\times$ token intervention)
  2. `(w=160, d=5, bpe8k, untied)`: $D = 20 N_{\text{nonemb}}$ vs $D = 60 N_{\text{nonemb}}$ ($3\times$ token intervention)
  3. `(w=128, d=4, neox, untied)`: $D = 20 N_{\text{nonemb}}$ vs $D = 60 N_{\text{nonemb}}$ ($3\times$ token intervention)
- **Preregistered Hypothesis `H31-A`:**
  On the exact same GPU in randomized order, $L(60 N_0) - L(20 N_0) < 0$ on all `3/3` pairs, and Theorem 3's zero-shot closed-form shift $G[(60 N_0/10^9)^{-\gamma} - (20 N_0/10^9)^{-\gamma}]$ (using E5's $(G = 0.4253, \gamma = 0.3844)$) achieves strictly lower MAE than the $N$-only (zero-shift) rival model across all 3 pairs.

### Part 31B: Second Architecture Family — Sparse MoE Transformer (6 Runs)
- **Architecture:** `moe_model.py` — replaces each Transformer block's dense SwiGLU FFN with a 4-expert top-2 Sparse MoE layer (each expert has hidden dimension `ffn_hidden(w) // 2`, so **active FFN FLOPs/parameters per token match the dense Transformer**, while total non-embedding parameters $N_{\text{nonemb,total}}$ are ~`2×` larger due to 4 experts, with Switch-Transformer load-balancing auxiliary loss `0.01`).
- **Grid (3 widths × 2 tying modes = 6 runs, `neox` `V=50,432`, `seed=0`, `--no-cooldown`, matched $D = 20 N_{\text{nonemb,active}}$ and `5%` warmup):**
  - `w ∈ {128, 160, 224}` × `{tied, untied}` (`N_emb` doubles from `6.5M–11.3M` to `12.9M–22.6M` at identical active & total body parameters!).
- **Preregistered Hypothesis `H31-B`:**
  On Sparse MoE Transformers, doubling embedding parameters via untying at fixed body size produces small loss changes (`|mean(L_untied - L_tied)| < 0.10 nats`), and non-embedding counting ($c=0$, using either $N_{\text{nonemb,active}}$ or $N_{\text{nonemb,total}}$) yields strictly lower `tied+untied` pooled 1D power-law RMSE than embedding-inclusive counting ($c=1$, adding $N_{\text{emb}}$).
