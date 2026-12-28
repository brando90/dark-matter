# Experiment 34 Results: Multi-Width, Multi-Seed GPU Data-Repetition Arm (60 Runs) & Continuous $c$ Profiling on Non-Attention Gated Causal-Conv Net (30 Runs)

**Status:** COMPLETE (`90/90` runs, `0` failures)
**Last updated:** 12-28-2026 15:10 CST
**Preregistration:** [PREREG.md](PREREG.md) (committed prior to GPU execution at `2c4392e`)
**Hardware:** Identical NVIDIA RTX A4000 GPUs on SNAP `mercury2` (`0, 1, 3, 8, 9`; `assert len(devices) == 1`; `bpe8k` $V=8{,}192$, `bfloat16`, WSD `15%` linear cooldown, `z_loss=1e-4`, independent weight decay `1e-4/lr`)
**Script:** [run_exp34.py](run_exp34.py) | **Summary JSON:** [out/summary.json](out/summary.json) | **Continuous $c$ Grid:** [out/c_profile_grid.csv](out/c_profile_grid.csv)

## Phase Tracker

| Phase | Scope | Runs | Status |
|---|---|---:|---|
| Setup & Prereg | `PREREG.md`, `train_exp34.py`, `run_exp34.py` (`2c4392e`) | — | DONE |
| Part 34A | 4 widths × 3 matched-`(bs, lr)` arms × 5 seeds (`DenseTransformer`) | 60 / 60 (`0` failed) | DONE |
| Part 34B | 5 smooth widths (`d=w//32`) × `{tied, untied}` × 3 seeds (`NonAttentionCausalConvLM`) | 30 / 30 (`0` failed) | DONE |
| Analysis & Verification | `run_exp34.py`, continuous $c$ profile + $3\times B=1{,}000$ CIs | — | DONE |

---

## 1. Part 34A: Multi-Width, Multi-Seed GPU Data-Repetition Arm (`60/60` Runs, Zero `bs`/`lr` Confound)

At every width $w \in \{96, 128, 160, 192\}$ (`5` paired seeds each, exact constant aspect ratio `d = w // 32`, smooth `h`, **identical `bs` and identical `lr` across all 3 arms**):
- `A_short_1x`: $U = 12 N_0$ unique tokens (`1` epoch), $S_0$ steps.
- `B_rep_3x`: **identical $U = 12 N_0$ unique window pool** repeated `3` epochs (per-epoch reshuffle), $S_3 = 3 S_0$ steps, identical `bs` and `lr`.
- `C_fresh_1x`: $U = 36 N_0$ fresh unique tokens (`1` epoch), $S_3 = 3 S_0$ steps, identical `bs` and `lr`.

| Width ($N_0$) | `bs` / `lr` | `A_short` ($S_0$) | `B_rep3x` ($3S_0$) | `C_fresh` ($3S_0$) | **$\Delta_{\text{steps}} = B - A$** (`95% CI`, neg) | **$\Delta_{\text{unique}} = C - B$** (`95% CI`, neg) | **Step / Unique Share** |
|---:|---|---:|---:|---:|---|---|---:|
| `96` (`0.332M`) | `12 / 6.8e-3` | `6.9676` (`SD .142`) | `6.4324` (`SD .004`) | `6.4088` (`SD .011`) | **`-0.5352`** (`[-0.7099, -0.3605]`, `5/5`) | **`-0.0236`** (`[-0.0324, -0.0149]`, `5/5`) | `95.8% / 4.2%` |
| `128` (`0.803M`) | `24 / 6.0e-3` | `6.8108` (`SD .026`) | `6.0826` (`SD .035`) | `6.0676` (`SD .024`) | **`-0.7282`** (`[-0.7693, -0.6871]`, `5/5`) | `-0.0150` (`[-0.0540, +0.0240]`, `4/5`) | `98.0% / 2.0%` |
| `160` (`1.510M`) | `32 / 5.4e-3` | `6.3807` (`SD .035`) | `5.6111` (`SD .040`) | `5.5947` (`SD .035`) | **`-0.7697`** (`[-0.8609, -0.6785]`, `5/5`) | `-0.0163` (`[-0.0590, +0.0263]`, `3/5`) | `97.9% / 2.1%` |
| `192` (`2.654M`) | `48 / 4.9e-3` | `6.0099` (`SD .049`) | `5.1890` (`SD .066`) | `5.1954` (`SD .055`) | **`-0.8209`** (`[-0.9543, -0.6875]`, `5/5`) | `+0.0064` (`[-0.0689, +0.0816]`, `2/5`) | `99.2% / 0.8%` |
| **Pooled (`20` pairs)** | — | — | — | — | **`-0.7135`** (`[-0.7801, -0.6469]`, **`20/20`**, $p < 10^{-5}$) | **`-0.0121`** (`[-0.0295, +0.0052]`, `14/20`, $p = 0.159$) | **`98.3% / 1.7%`** |

- **Pre-cooldown sensitivity check (identical constant-LR checkpoints):** $\Delta_{\text{steps}} = -0.7134$ (`[-0.7824, -0.6443]`, `20/20`, $p < 10^{-5}$) vs.\ $\Delta_{\text{unique}} = -0.0034$ (`[-0.0239, +0.0171]`, `14/20`, $p = 0.738$).
- **Preregistered hypothesis verdicts (reported honestly):**
  - `H34A-1` (all 12 cells `SD < 0.03`): **NOT PASSED** (`max_cell_sd = 0.1422` at tiny `w=96` `648`-step `A_short_1x`, dropping to `0.0043` once steps triple to `1,944`, reinforcing short-step variance!).
  - `H34A-2` (pure optimization-step effect): **STRONGLY CONFIRMED** (`20/20` negative across all 4 widths × 5 seeds, sign-flip $p = 1.0\times 10^{-5}$, accounting for **`98.3%`** of the total `-0.7256`-nat shift).
  - `H34A-3` (pure unique-token effect at 3 epochs): **NOT CONFIRMED** pooled (`-0.0121` nats, `14/20`, $p = 0.159$; only `w=96` shows a consistent `-0.0236`-nat unique-token gain `[-0.0324, -0.0149]`, `5/5`).
- **Scientific takeaway:** With **zero batch-size or learning-rate confound**, `98.3%` of the fixed-batch $12 N_0 \to 36 N_0$ short-horizon loss drop comes from **tripling optimization steps** (even on the exact same repeated tokens), whereas tripling unique tokens at fixed steps/bs/lr contributes only `1.7%` (`-0.0121` nats, consistent with Muennighoff et al. 2023's $<4$-epoch repetition regime).

---

## 2. Part 34B: Continuous $c \in [0, 1]$ Profiling on Non-Attention Gated Multi-Scale Causal-Conv Net (`30/30` Runs)

Smooth constant-aspect-ratio `NonAttentionCausalConvLM` (`w ∈ {96, 128, 160, 192, 224}`, `d = w // 32`, `h/w ∈ [2.50, 2.75]`, matched $D/N_0 \in [19.91, 20.18]$, constant $S = 2{,}048$ steps across all 5 widths, `3` seeds × `{tied, untied}`):

| Width (`d`) | $N_{\text{nonemb}}$ | $N_{\text{emb}}$ (tied $\to$ untied) | Mean Tied | Mean Untied | **$\Delta$ (untied $-$ tied)** (`95% CI`, neg) |
|---:|---:|---|---:|---:|---|
| `96` (`3`) | `0.338M` | `0.79M` $\to$ `1.57M` | `6.1749` | `6.1404` | **`-0.0346`** (`[-0.0417, -0.0274]`, `3/3`) |
| `128` (`4`) | `0.814M` | `1.05M` $\to$ `2.10M` | `5.8027` | `5.7572` | **`-0.0455`** (`[-0.0562, -0.0348]`, `3/3`) |
| `160` (`5`) | `1.527M` | `1.31M` $\to$ `2.62M` | `5.5409` | `5.5052` | **`-0.0357`** (`[-0.0434, -0.0280]`, `3/3`) |
| `192` (`6`) | `2.678M` | `1.57M` $\to$ `3.15M` | `5.3275` | `5.2997` | **`-0.0277`** (`[-0.0354, -0.0201]`, `3/3`) |
| `224` (`7`) | `4.298M` | `1.84M` $\to$ `3.67M` | `5.1553` | `5.1321` | **`-0.0232`** (`[-0.0400, -0.0064]`, `3/3`) |
| **Pooled (`15` pairs)** | — | — | — | — | **`-0.0334`** (`[-0.0381, -0.0286]`, **`15/15`**, $p = 6.10\times 10^{-5}$) |

### Continuous $c \in [0, 1]$ Profile & Untruncated $B = 1{,}000$ Bootstrap 95% CIs

| Model / Estimator | $\hat{c}$ | Pooled Free-$E$ RMSE | Pooled Fixed-$E$ RMSE | **Strictly OOS Cross-Tie RMSE (Fixed-$E$ / Free-$E$)** | **$B=1{,}000$ 95% Bootstrap CI on $c$** |
|---|---:|---:|---:|---|---|
| **`c = 0.00` ($N_{\text{nonemb}}$)** | `0.0000` | `0.0177` | `0.0177` | `0.0342` / `0.0344` | — |
| `c = 0.04` (Exp 33 grid point) | `0.0400` | `0.0105` | `0.0109` | `0.0185` / `0.0194` | — |
| **Continuous $\hat{c}$ (Free-$E$)** | **`0.0576`** | **`0.0096`** | `0.0103` | `0.0159` (`\hat{c}=0.0599`) / **`0.0175`** (`\hat{c}=0.0568`) | Wild **`[0.0402, 0.0749]`**; Width-cluster **`[0.0258, 0.0924]`** (`0%` at `0`, max `0.0924`) |
| **Continuous $\hat{c}$ (Fixed-$E$)** | **`0.0549`** | — | **`0.0103`** | **`0.0159`** (`\hat{c}=0.0599`) | Wild **`[0.0396, 0.0705]`** (`0%` at `0`, max `0.0798`) |
| **`c = 1.00` ($N_{\text{total}}$)** | `1.0000` | `0.1117` | `0.1120` | **`0.2435` / `0.2800`** (`7.13×` / `8.14×` worse than `c=0`; **`15.32×`** worse than $\hat{c}$) | — |

- **Preregistered hypothesis verdicts:**
  - `H34B-1` ($c = 1.0$ fails $\ge 3\times$ OOS): **STRONGLY CONFIRMED** (`7.13×` fixed-$E$ / `8.14×` free-$E$ vs. $c=0$; **`15.32×`** vs. continuous $\hat{c} = 0.0599$).
  - `H34B-2` (continuous $\hat{c}$ bounded well below `1.0` & honest `c=0` check): **CONFIRMED WITH CLEAN ARCHITECTURAL NUANCE** — on this non-attention gated causal-conv net, untying helps reliably (`-0.0334` nats, `15/15`, $p = 6.10\times 10^{-5}$), and the continuous $B=1{,}000$ 95% CI **`[0.0402, 0.0749]`** (width-clustered **`[0.0258, 0.0924]`**) **excludes BOTH `c = 0` AND `c = 1`**, pinning the non-attention embedding weight tightly to $c \approx 0.055$--$0.060$ (`< 0.10`), in contrast to dense Transformers where $M_{A_V}$'s 95% CI includes `0` (`[0.0000, 0.0234]`).

**TLDR-end:** [dark-matter: Exp 34] `90/90` RTX A4000 runs complete (`0` failures): Part 34A isolates `98.3%` pure-step (`-0.7135` nats, `20/20`, $p<10^{-5}$) vs `1.7%` pure unique-token (`-0.0121` nats, $p=0.159$) at identical `(bs, lr)`; Part 34B pins non-attention causal-conv continuous $\hat{c}=0.0576$ (`B=1000` CI `[0.0402, 0.0749]`, width-cluster `[0.0258, 0.0924]`), with `c=1` failing `7.13×`–`15.32×` strictly OOS.
