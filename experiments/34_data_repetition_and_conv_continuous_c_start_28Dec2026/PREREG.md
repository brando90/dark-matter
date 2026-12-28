# Experiment 34 Preregistration: Multi-Width, Multi-Seed Data-Repetition Arm & Continuous $c$ Profiling on Non-Attention Gated Causal-Conv Net

- **Date:** 2026-12-28 (committed to `main` prior to GPU execution)
- **Hardware:** Identical NVIDIA RTX A4000 GPUs on SNAP `mercury2` (`bfloat16`, `bpe8k` $V=8{,}192$, byte-matched reference nats via `bpt.json`, `z_loss=1e-4`, independent weight decay `1e-4/lr`, `beta2=0.99`, WSD linear warmup `100` steps + constant LR + `15%` linear cooldown to `0`).
- **Motivation:** Directly closes Round-4 ICML 2027 Area Chair critiques on Exp 33:
  1. Exp 33A confounded steps $S$ with batch size (`8..72`) and untuned $\sqrt{\mathrm{bs}}$-scaled LR (`0.0066..0.0199`), causing high variance (`SD=0.2747`) in `d36_s1024`.
  2. Exp 33B tested only 1 seed, 4 widths (with irregular `w=192, d=5`), and 3 discrete values $c \in \{0.00, 0.04, 1.00\}$.

---

## Part 34A: Multi-Width, Multi-Seed GPU Data-Repetition Arm (`60` Runs)

### Design (`0` batch-size confound, `0` LR confound)
- **Architecture:** Dense SwiGLU Transformer (`bpe8k`, untied, `ctx=512`, exact constant aspect ratio `d = w // 32`, smooth `h = 32 * round(8*w / 96)`).
- **4 Widths:** `w ∈ {96 (d=3, h=256), 128 (d=4, h=352), 160 (d=5, h=416), 192 (d=6, h=512)}`.
- **5 Seeds per cell:** `seed ∈ {0, 1, 2, 3, 4}` (total `4 × 3 × 5 = 60` runs).
- **3 Matched-`(bs, lr)` Arms per `(width, seed)`** (exact same `bs` and `lr` across all 3 arms at width $w$):
  - **`A_short_1x`:** Unique training pool $U = 12 N_0$ tokens (`1` epoch), $S_0$ steps, WSD cooldown over final `15%` of $S_0$.
  - **`B_rep_3x`:** **Identical unique training pool $U = 12 N_0$** (the exact same windows as `A_short_1x`, repeated for `3` epochs with deterministic per-epoch reshuffling), $S_3 = 3 S_0$ steps, **identical `bs` and `lr`**, WSD cooldown over final `15%` of $S_3$.
  - **`C_fresh_1x`:** **Fresh unique training pool $U = 36 N_0$** (`1` epoch, zero repetition), $S_3 = 3 S_0$ steps, **identical `bs` and `lr`**, WSD cooldown over final `15%` of $S_3$.
- **Exact Telescoping Decomposition per `(width, seed)`:**
  $$\Delta_{\text{total}} = L(C) - L(A) = \underbrace{[L(B) - L(A)]}_{\Delta_{\text{steps}}\ (\text{same } U,\ \text{same bs/lr})} + \underbrace{[L(C) - L(B)]}_{\Delta_{\text{unique}}\ (\text{same } S,\ \text{same bs/lr})}.$$
- **Pre-registered Hypotheses & Criteria:**
  - `H34A-1` (Stability): Seed SD across all 12 `(width, arm)` cells `< 0.03` nats (eliminating Exp 33A's `0.2747` instability).
  - `H34A-2` (Non-zero pure-step effect): Paired $\Delta_{\text{steps}} = L(B) - L(A) < 0$ across widths (`>= 13/20` paired width-seeds negative, pooled two-sided sign-flip $p < 0.01$).
  - `H34A-3` (Non-zero pure-unique-token effect): Paired $\Delta_{\text{unique}} = L(C) - L(B) < 0$ across widths (quantifying exact unique-token share $|\Delta_{\text{unique}}| / (|\Delta_{\text{steps}}| + |\Delta_{\text{unique}}|)$ per width with 95% $t$-CI).

---

## Part 34B: Continuous $c \in [0, 1]$ Profiling on Non-Attention Gated Causal-Conv Net (`30` Runs)

### Design
- **Architecture:** `NonAttentionCausalConvLM` (zero $Q K^\top$ self-attention; gated multi-scale causal depthwise convolutions `k=7, dil ∈ {1, 4, 16}` + SwiGLU FFN; exact constant aspect ratio `d = w // 32`, smooth `h = 32 * round(8*w / 96)`).
- **5 Smooth Widths:** `w ∈ {96 (d=3), 128 (d=4), 160 (d=5), 192 (d=6), 224 (d=7)}`.
- **Tying × Seeds:** `{tied, untied}` × `3` seeds (`seed ∈ {0, 1, 2}`) = `30` runs.
- **Controlled Budget & Steps:** Matched $D / N_{\text{nonemb}} = 20$ AND constant gradient steps $S = 2{,}048$ across all 5 widths (`ctx=256`, `bs` scaled to $N_0$), WSD cooldown (`15%`).
- **Pre-registered Analysis & Hypotheses:**
  - Report per-width paired untying effect $\Delta_{\text{tie}}(w) = L_{\text{untied}}(w) - L_{\text{tied}}(w)$ with 3-seed mean, SD, SE, and 95% $t$-CI.
  - Profile $c \in [0, 1]$ continuously (`201`-point grid + bounded scalar optimization) for (i) pooled free-$E$ RMSE, (ii) pooled fixed-$E=1.8$ RMSE, and (iii) strictly out-of-sample cross-tie RMSE.
  - Compute untruncated $B = 1{,}000$ DOF-scaled wild-bootstrap 95% CIs on continuous $\hat{c} \in [0, 1]$ (both free-$E$ and fixed-$E$).
  - `H34B-1`: $c = 1.0$ fails severely vs.\ both $c = 0.0$ and $\hat{c}_{\text{OOS}}$ (`>= 3×` worse strictly-OOS cross-tie RMSE).
  - `H34B-2`: Continuous $\hat{c}$ and its 95% bootstrap CI are bounded well below `1.0` (we report honestly whether `0.0` lies inside or outside the 95% CI).
