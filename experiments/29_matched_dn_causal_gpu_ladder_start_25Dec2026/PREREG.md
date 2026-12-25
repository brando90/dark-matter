# Experiment 29 Preregistration: Matched-$D/N_{\text{nonemb}} = 20$ Multi-Seed Causal GPU Validation Ladder

- **Date:** 2026-12-25 (preregistered prior to launching any GPU training)
- **Repository:** `brando90/dark-matter`
- **Hardware:** SNAP `mercury2` (NVIDIA RTX A4000 16 GB GPUs, using only idle GPUs with `< 1500 MiB` used memory; outputs and staged data on `/dfs/scratch0/brando9/exp29_matched_dn/`).

## 1. Scientific Motivation

In Experiment 24, our analysis of the E5 (`102`-run) embedding ladder revealed that fixing the token budget to $D = 20 N_{\text{ref}}$ (where $N_{\text{ref}} = N_{\text{nonemb}} + 50432 w$) creates a $5.45\times$ overtraining gradient in $D / N_{\text{nonemb}}$ from $143.15$ at $w=128$ down to $26.25$ at $w=704$. That gradient depresses small-width losses relative to a pure 1D $N_{\text{nonemb}}$ asymptote, producing E5's negative reverse-ladder extrapolation residual (`P3 = -0.082 nats` on `untied-50k`).

Experiment 29 performs a **direct causal intervention** in real neural language model pretraining: we hold the non-embedding token-to-parameter ratio identically constant at
$$D_{\text{bytes}}(w) = 20 \cdot N_{\text{nonemb}}(w) \cdot \text{bpt}_{\text{neox}}$$
across every width, vocabulary, weight-tying mode, and random seed, eliminating the $5.45\times$ $D/N_{\text{nonemb}}$ gradient completely.

## 2. Exact Experimental Grid (48 Runs)

Architecture, optimizer, and RefinedWeb validation slice match `experiments/dm4_embedding_ladder/{train.py,model.py}` identically (OpenLM/Porian recipe: AdamW $\beta_1 = 0.9$, independent weight decay $10^{-4}$, z-loss $10^{-4}$, grad clip $1.0$, bf16, context $2048$, linear warmup over $5\%$ of total tokens `warmup_tokens = N_nonemb`, then constant LR, plus a WSD linear cooldown branch over the final $20\%$ of the budget `cool@20`).

| Width $w$ | Depth $d$ | $N_{\text{nonemb}}$ | $N_{\text{ref}} = N_{\text{nonemb}} + 50432 w$ | $\text{tpp}_{\text{ref}} = 20 N_{\text{nonemb}} / N_{\text{ref}}$ | `lr` | `bs` | `beta2` | `warmup_tokens` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 4 | 1,048,576 | 7,503,872 | 2.79475983 | 0.0115 | 28 | 0.99 | 1,048,576 |
| 160 | 5 | 1,740,800 | 9,809,920 | 3.54906054 | 0.0105 | 32 | 0.99 | 1,740,800 |
| 224 | 6 | 4,300,800 | 15,597,568 | 5.51470588 | 0.0090 | 44 | 0.99 | 4,300,800 |
| 288 | 8 | 7,962,624 | 22,487,040 | 7.08196721 | 0.0080 | 56 | 0.99 | 7,962,624 |
| 320 | 9 | 12,533,760 | 28,672,000 | 8.74285714 | 0.0074 | 64 | 0.99 | 12,533,760 |
| 384 | 10 | 17,694,720 | 37,060,608 | 9.54907162 | 0.0068 | 80 | 0.99 | 17,694,720 |

- **Factors:** $6$ widths $\times$ $2$ tying modes (`tied`, `untied`) $\times$ $2$ tokenizers (`bpe8k` [$V=8192$], `neox` [$V=50432$]) $\times$ $2$ random seeds (`0`, `1`) = **48 runs** (each producing both `const` and WSD `cool` validation losses in common reference nats per NeoX token `y`).
- **Span:** $N_{\text{nonemb}}$ spans $16.88\times$ ($1.05\text{M} \to 17.69\text{M}$), while $N_{\text{emb}}/N_{\text{nonemb}}$ on `untied-50k` spans $12.31\times$ at $w=128$ down to $2.19\times$ at $w=384$ — directly in the peak embedding-dominated regime where Theorems 1–3 predict maximal effects.

## 3. Preregistered Controls-First Gates (Run Before Real Fits)

- **Gate `G29-1` (Synthetic 6-width LRT calibration):** On synthetic 6-width ladders matching this exact design (`w ∈ {128, 160, 224, 288, 320, 384}`) with realistic seed noise `sd = 0.005`, the parametric-bootstrap LRT (`B = 400`) must have null false-positive rate $\le 0.15$ ($\le 3/20$ replicates at $\alpha = 0.05$) and planted two-term power $\ge 0.80$ ($\ge 16/20$) at planted fast term amplitude matching Theorem 1's $c=1$ prediction.
- **Gate `G29-2` (Empirical seed-to-seed variance):** Measure pooled seed-to-seed standard deviation $\hat{\sigma}_{\text{seed}}$ across all 24 `(width, tie, vocab)` seed pairs (`seed 0` vs `seed 1`) for both `const` and `cool`, and confirm all 48 runs finish with finite loss and exact byte budget match (`D_bytes / (20 * N_nonemb * bpt_ref) ≈ 1.00`).

## 4. Preregistered Causal Hypotheses

Evaluated primarily on WSD-cooled losses (`cool`, averaged over seeds `0, 1` per cell, and reported on `const` and per-seed as sensitivity checks):

1. **`H29-1` (Spurious dark matter under $c=1$ vs null under $c=0$):**
   On each of the 4 single-arm 6-width ladders (`untied-neox`, `tied-neox`, `untied-bpe8k`, `tied-bpe8k`), the LRT statistic $T_{\text{obs}}(c=1)$ is strictly larger than $T_{\text{obs}}(c=0)$ on the 50k arms, and at $c=0$ (`N_nonemb`) no single-arm 6-width ladder shows a statistically significant two-term rejection ($p > 0.05$).
2. **`H29-2` (Cross-vocabulary tokenization efficiency dominates embedding counting):**
   At matched $D/N_{\text{nonemb}}=20$, the per-width loss gap $\Delta_V(w) = L_{\text{bpe8k}}(w) - L_{\text{neox}}(w)$ is strictly positive at every width and strictly monotonically decreasing with width (Spearman $\rho < -0.9$), and $M_{A_V}(c=0)$ beats $M_1(c)$ by $\Delta\text{BIC} \ge 6$ and lower leave-one-width-out cross-validation (LOWO-CV) RMSE.
3. **`H29-3` (Causal elimination of E5's negative 1D reverse-ladder residual):**
   Fitting a 1D $N_{\text{nonemb}}$-only power law $E + A N_{\text{nonemb}}^{-\alpha}$ on the upper 3 widths (`w ∈ {288, 320, 384}`) and extrapolating downward to the lower 3 widths (`w ∈ {128, 160, 224}`) yields a mean reverse-ladder residual $|\overline{r}_{\text{rev}}|$ dramatically smaller in magnitude than E5's `-0.082 nats` (target threshold $|\overline{r}_{\text{rev}}| < 0.025$ nats on `untied-neox` and across all 4 arms).

---

## Amendment 1 (2026-12-25, Recorded Prior to Any Real Analysis)

1. **Grid scoped to exact 40-run E5 Phase-1 paired design (`w ∈ {128, 160, 224, 288, 320}`):**
   During initial launch on `mercury2` (16 GB RTX A4000 GPUs), `w384` `neox` runs dropped to `micro-batch=1` (`~6.7 s/step × 2,165 steps ≈ 3.5–4.0 h` per run). To complete the full multi-seed causal factorial cleanly within ~45 minutes across 9 idle GPUs while matching E5 Phase 1 **1-for-1 across all 5 widths** (`w ∈ {128, 160, 224, 288, 320}`, $12.0\times$ span in $N_{\text{nonemb}}$ where E5's $D_{\text{ref}}/N_{\text{nonemb}}$ drops $3.13\times$ from $143.15$ to $45.76$), we scope Experiment 29 to the **40 paired runs** ($5$ widths $\times$ $2$ ties $\times$ $2$ tokenizers $\times$ $2$ seeds). Only the smoke run `w128_neox_untied_s0` had completed prior to this amendment; zero real-data fits or comparisons had been run.

2. **Controls-First Gate `G29-1` Power Finding & New Control Gate `G29-3`:**
   Running `G29-1` before real analysis revealed `2/20` (`0.10`) null FPR (PASS) but `0/20` planted `c=1` 2-term LRT power on the embedding-dominated `w128..w384` span because $N_{c=1}$ spans only `4.0×` (`3.2×` on `w128..w320`), allowing a 1-term power law in $N_{c=1}$ to absorb curvature into an inflated slope $\hat{\alpha}(c=1) \gg \hat{\alpha}(c=0)$. We preserve `G29-1` honestly as a controls-first power finding and preregister **Gate `G29-3`** (verified before real fits) on the exact 5-width `w128..w320` design for our three causal hypotheses:
   - **`H29-1` (Theorem 1 — Within-width tying invariance & $c=1$ distortion at matched $D/N_{\text{nonemb}}=20$):** Comparing `tied` vs `untied` at identical width and vocabulary (`N_emb` doubles while `N_nonemb` is fixed) yields near-zero or non-beneficial untying gap, and $c=0$ yields strictly lower `tied+untied` pooled RMSE than $c=1$ (`N_total`).
   - **`H29-2` (Theorem 2 — Cross-vocabulary tokenization efficiency at matched $D/N_{\text{nonemb}}=20$):** $\Delta_V(w) = L_{\text{bpe8k}}(w) - L_{\text{neox}}(w) > 0$ decays strictly monotonically across `w128..w320` ($\rho \le -0.9$), and $M_{A_V}(c=0)$ beats $M_1(c)$ on BIC and 5-fold LOWO-CV RMSE.
   - **`H29-3` (Theorem 3 — Direct paired causal intervention $L_{\text{E5}}(w) - L_{\text{Exp29}}(w)$):** Directly comparing E5 (`D = 20 N_ref`) against Exp 29 (`D = 20 N_nonemb`) on the exact same 5 widths yields: (i) $L_{\text{E5}}(w) - L_{\text{Exp29}}(w) < 0$ at every width, shrinking strictly monotonically in magnitude from `w128` to `w320` in alignment with Theorem 3's closed-form $G(D_{\text{E5}}^{-\gamma} - D_{\text{Exp29}}^{-\gamma})$ ($\rho > 0.9$), and (ii) 1D $c=0$ reverse-ladder extrapolation (`w288,320 -> w128,160,224`) is substantially closer to zero (less negative) on Exp 29 than on E5.
