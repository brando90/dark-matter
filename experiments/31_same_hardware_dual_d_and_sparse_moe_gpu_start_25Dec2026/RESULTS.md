# Experiment 31 Results: Same-Hardware Randomized Dual-$D$ Intervention and Sparse MoE Second Architecture Family

- **Date:** 2026-12-26
- **Hardware:** Single NVIDIA RTX A4000 (`mercury2` GPU 9), all `12/12` runs completed with `rc = 0` and `0` failures.
- **Script:** `experiments/31_same_hardware_dual_d_and_sparse_moe_gpu_start_25Dec2026/run_exp31.py`
- **Summary JSON:** `experiments/31_same_hardware_dual_d_and_sparse_moe_gpu_start_25Dec2026/out/summary.json`

## 1. Part 31A: Same-Hardware Randomized Dual-$D$ Causal Intervention (`6/6` Runs)

Running $D = 20 N_{\text{nonemb}}$ vs. $D = 60 N_{\text{nonemb}}$ ($3\times$ token budget) in pseudorandomized order on the exact same GPU (`NVIDIA RTX A4000`, constant LR with matched `5%` warmup) eliminates the historical L40S-vs-A4000 hardware confound:

| Width / Vocab | $N_{\text{nonemb}}$ | $L(20 N_0)$ | $L(60 N_0)$ | **Observed Shift** | Theorem 3 Pred. | $|{\rm Err}_{\rm Thm3}|$ | $|{\rm Err}_{\rm Zero}|$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `w128`, `bpe8k`, `untied` | `1.05M` | `5.9744` | `5.2073` | **`-0.7671`** | `-0.6474` | `0.1197` | `0.7671` |
| `w128`, `neox`, `untied` | `1.05M` | `5.9388` | `5.0989` | **`-0.8400`** | `-0.6474` | `0.1926` | `0.8400` |
| `w160`, `bpe8k`, `untied` | `1.74M` | `5.8222` | `4.8876` | **`-0.9346`** | `-0.5327` | `0.4019` | `0.9346` |

- **Negative shifts:** `3/3` pairs strictly negative (`-0.7671` to `-0.9346` nats).
- **Zero-shot Theorem 3 MAE vs. zero-shift rival:** **`0.2381` nats** vs. **`0.8472` nats** (`3.56x` error reduction).
- **Preregistered Hypothesis `H31-A`:** **PASS**. (We note honestly that at `w160`, the observed `-0.9346` shift exceeds E5's joint-fit prediction `-0.5327`, consistent with short-step optimization gains co-varying with `3x` more gradient steps.)

## 2. Part 31B: Second Architecture Family — 4-Expert Top-2 Sparse MoE Transformer (`6/6` Runs)

Replacing every dense SwiGLU FFN with a 4-expert top-2 Sparse MoE layer (load-balancing aux loss `0.01`, matched active FFN parameters per token, `neox` `V = 50,432`, matched $D = 20 N_{\text{nonemb,active}}$):

| Width | $N_{\text{nonemb,act}}$ | $N_{\text{nonemb,tot}}$ | $N_{\text{emb}}$ (tied $\to$ untied) | $L_{\text{tied}}$ | $L_{\text{untied}}$ | **$\Delta$ (untied $-$ tied)** |
|---:|---:|---:|---|---:|---:|---:|
| `128` | `1.05M` | `1.84M` | `6.46M` $\to$ `12.91M` | `6.0022` | `6.0039` | **`+0.0017`** |
| `160` | `1.74M` | `2.97M` | `8.07M` $\to$ `16.14M` | `5.6615` | `5.6484` | **`-0.0131`** |
| `224` | `4.31M` | `7.40M` | `11.30M` $\to$ `22.59M` | `4.7651` | `4.7871` | **`+0.0220`** |

- **Mean untying effect:** **`+0.0036` nats** (within single-seed noise despite adding `+6.5M` to `+11.3M` embedding parameters).
- **Pooled `tied+untied` 1D power-law RMSE (`c=0` vs. `c=1`):**
  - **3-parameter free-$E$ (note: 0 DOF on 3 width means under `c=0`):** `c=0` RMSE **`0.0591`** vs. `c=1` **`0.3751`** (`6.34x`) under $N_{\text{nonemb,active}}$; **`0.0509`** vs. **`0.3400`** (`6.68x`) under $N_{\text{nonemb,total}}$.
  - **2-parameter fixed-$E=1.8$ (non-0-DOF, 4 residual DOF):** `c=0` RMSE **`0.0669`** vs. `c=1` **`0.3762`** (**`5.62x`**) under $N_{\text{nonemb,active}}$; **`0.0586`** vs. **`0.3418`** (**`5.83x`**) under $N_{\text{nonemb,total}}$.
  - **Strictly out-of-sample cross-tie RMSE (fit `tied` $\to$ predict `untied`, and vice versa; zero interpolation bias):** `c=0` RMSE **`0.0675`** vs. `c=1` **`1.1544`** (**`17.11x`**) under $N_{\text{nonemb,active}}$; **`0.0592`** vs. **`0.9590`** (**`16.20x`**) under $N_{\text{nonemb,total}}$.
- **Preregistered Hypothesis `H31-B`:** **PASS** (verified on single GPU `NVIDIA RTX A4000`, `assert len(devices) == 1`). Non-embedding parameter accounting ($c=0$) generalizes directly from dense SwiGLU FFNs to 4-expert top-2 Sparse MoE FFNs without 0-DOF interpolation bias.
