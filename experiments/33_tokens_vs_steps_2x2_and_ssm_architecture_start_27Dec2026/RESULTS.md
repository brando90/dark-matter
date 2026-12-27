# Experiment 33 Results: Causal 2×2 Tokens-vs-Steps Separation and Genuinely Non-Attention SSM Architecture

- **Date:** 2026-12-27
- **Hardware:** Single Apple Silicon GPU (`mps`, PyTorch 2.7.0 `bfloat16`, `ctx = 512`), all `16/16` pseudorandomized runs completed with `0` failures (`assert len(devices) == 1`).
- **Script:** `experiments/33_tokens_vs_steps_2x2_and_ssm_architecture_start_27Dec2026/run_exp33.py`
- **Summary JSON:** `experiments/33_tokens_vs_steps_2x2_and_ssm_architecture_start_27Dec2026/out/summary.json`

## 1. Part 33A: Causal 2×2 Factorial Separating Tokens $D$ from Gradient Steps $S$ (`8/8` Runs)

Dense SwiGLU Transformer (`w=128, d=4, bpe8k, untied`, `N_nonemb = 1,048,576`, `2` seeds per cell, constant LR with `5%` linear warmup and $\sqrt{\text{bs}/24}$ scaling):

| Cell | Tokens $D$ | Steps $S$ | `bs` | Mean Loss (ref nats) | 2-Seed SD | 2-Seed SE |
|---|---:|---:|---:|---:|---:|---:|
| `d12_s1024` | `12 N_0` | `1,024` | `24` | `6.8021` | `0.0230` | `0.0163` |
| `d36_s1024` | `36 N_0` | `1,024` | `72` | `6.7677` | `0.2747` | `0.1942` |
| `d12_s3072` | `12 N_0` | `3,072` | `8` | `6.4903` | `0.0097` | `0.0068` |
| `d36_s3072` | `36 N_0` | `3,072` | `24` | `6.3583` | `0.0010` | `0.0007` |

- **Main effects & decomposition:**
  - **Pure-token main effect ($\bar{\Delta}_D$ at fixed $S$):** **`-0.0832` nats** (`-0.0344` at `S=1024`, `-0.1319` at `S=3072`) — **`18.7%`** of $|\bar{\Delta}_D| + |\bar{\Delta}_S|$.
  - **Pure-step main effect ($\bar{\Delta}_S$ at fixed $D$):** **`-0.3607` nats** (`-0.3119` at `D=12`, `-0.4094` at `D=36`) — **`81.3%`** of $|\bar{\Delta}_D| + |\bar{\Delta}_S|$.
  - **Interaction $\Delta_{D \times S}$:** `-0.0975` nats; **total shift `(36 N_0, 3072) - (12 N_0, 1024)`:** **`-0.4438` nats**.
- **Preregistered quantitative rival comparison (MAE across the 3 non-baseline shifts):**
  - **Rival 1 (Pure Chinchilla Token Law, Theorem 3):** MAE = **`0.5087` nats** (`token_beats_step_rival = false`).
  - **Rival 2 (Pure Step Law):** MAE = **`0.3237` nats**.
  - **Rival 3 (Equal 50/50 Token+Step Split):** MAE = **`0.3007` nats**.
- **Honest scientific takeaway:** In the short-horizon small-model regime (`1,024–3,072` steps), increasing $D$ at fixed batch size conflates token budget (`18.7%`) with gradient-step optimization horizon (`81.3%`). This explains why fixed-`bs` dual-$D$ shifts in Experiment 31A exceeded pure-$D$ Theorem 3 predictions by 16%–43%, and reinforces that **optimization-horizon effects—not irreducible dark-matter terms in $N$—drive small-scale loss deviations** (note also the elevated 2-seed variance `SD=0.2747` at large `bs=72, lr=0.0199`).

## 2. Part 33B: Genuinely Non-Attention Second Architecture Family — Gated Multi-Scale Causal Conv SSM (`8/8` Runs)

`NonAttentionSSMLM` (zero $Q K^T$ self-attention; 4 widths `w ∈ {96, 128, 160, 192}` × `{tied, untied}`, `bpe8k` `V=8,192`, matched $D = 15 N_{\text{nonemb}}$, `>= 1,000` steps per width, positive DOF even for 3-parameter free-$E$):

| Width | $N_{\text{nonemb}}$ | $N_{\text{emb}}$ (tied $\to$ untied) | $L_{\text{tied}}$ | $L_{\text{untied}}$ | **$\Delta$ (untied $-$ tied)** |
|---:|---:|---|---:|---:|---:|
| `96` | `0.34M` | `0.79M` $\to$ `1.57M` | `6.4391` | `6.3811` | **`-0.0580`** |
| `128` | `1.06M` | `1.05M` $\to$ `2.10M` | `6.0150` | `5.9666` | **`-0.0484`** |
| `160` | `1.76M` | `1.31M` $\to$ `2.62M` | `5.7592` | `5.7208` | **`-0.0384`** |
| `192` | `2.23M` | `1.57M` $\to$ `3.15M` | `5.6515` | `5.6214` | **`-0.0301`** |

- **Mean untying effect:** **`-0.0437` nats** (strictly monotonic decrease in magnitude with width).
- **Model comparison (`c = 0.00` vs. live alternative `c = 0.04` vs. full `c = 1.00`):**

| Convention | Pooled Free-$E$ RMSE (pos. DOF) | Pooled Fixed-$E=1.8$ RMSE | **Strictly OOS Cross-Tie RMSE** |
|---|---:|---:|---:|
| **`c = 0.00` ($N_{\text{nonemb}}$)** | `0.0337` | `0.0351` | **`0.0524`** |
| **`c = 0.04` (live alternative)** | **`0.0254`** | **`0.0271`** | **`0.0346`** |
| **`c = 1.00` ($N_{\text{total}}$)** | `0.1116` | `0.1117` | **`0.2545`** |

- **Honest scientific takeaway:** Full embedding counting (`c=1.00`) still fails severely on a genuinely non-Attention architecture (**`4.86x`** worse strictly-OOS cross-tie RMSE than `c=0.00`, **`7.36x`** worse than `c=0.04`; `c0_beats_c1_oos = true`). Simultaneously, unlike dense Transformers where untying was null/harmful, untying consistently helps slightly (`-0.030` to `-0.058` nats) on our shallow `NonAttentionSSMLM`, so **`c = 0.04` outperforms exact `c = 0.00`** (`0.0346` vs. `0.0524`, ratio `0.66x`; `c0_beats_c004_oos = false`). Thus `c ≈ 0` (versus `c = 1`) is architecture-general, while small non-zero embedding contributions (`c ~ 0.04`) can arise in shallow non-attention architectures.
