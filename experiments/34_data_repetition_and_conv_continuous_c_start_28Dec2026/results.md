# Experiment 34 Results: Multi-Width, Multi-Seed GPU Data-Repetition Arm (60 Runs) & Continuous $c$ Profiling on Non-Attention Gated Causal-Conv Net (30 Runs)

**Status:** COMPLETE (`90/90` runs, `0` failures)
**Last updated:** 12-28-2026 17:20 CST (post Round-5 Dual-Family QA reconciliation)
**Preregistration:** [PREREG.md](PREREG.md) (`PREREG.md` and `train_exp34.py` committed prior to GPU execution at `2c4392e`; analysis script `run_exp34.py` added at `9801966` and updated with nested LOWO cross-tie & share CIs after Round-5 QA)
**Hardware:** Identical NVIDIA RTX A4000 GPUs on SNAP `mercury2` (`0, 1, 3, 8, 9`; `assert len(devices) == 1`; `bpe8k` $V=8{,}192$, `bfloat16`, WSD `15%` linear cooldown, `z_loss=1e-4`, independent weight decay `1e-4/lr`)
**Script:** [run_exp34.py](run_exp34.py) | **Summary JSON:** [out/summary.json](out/summary.json) | **Continuous $c$ Grid:** [out/c_profile_grid.csv](out/c_profile_grid.csv)

## Phase Tracker

| Phase | Scope | Runs | Status |
|---|---|---:|---|
| Setup & Prereg | `PREREG.md`, `train_exp34.py` (`2c4392e`); `run_exp34.py` (`9801966`) | — | DONE |
| Part 34A | 4 widths × 3 matched-`(bs, lr)` arms × 5 seeds (`DenseTransformer`) | 60 / 60 (`0` failed) | DONE |
| Part 34B | 5 smooth widths (`d=w//32`) × `{tied, untied}` × 3 seeds (`NonAttentionCausalConvLM`) | 30 / 30 (`0` failed) | DONE |
| Analysis & Verification | `run_exp34.py`, nested LOWO cross-tie OOS, continuous $c$ profile + $B=1{,}000$ CI | — | DONE |

---

## 1. Part 34A: Multi-Width, Multi-Seed GPU Data-Repetition Arm (`60/60` Runs)

At every width $w \in \{96, 128, 160, 192\}$ (`5` paired seeds each, exact constant aspect ratio `d = w // 32`, smooth `h`, **identical `bs` and peak `lr` across all 3 arms**):
- `A_short_1x`: $U = 12 N_0$ unique tokens (`1` epoch), $S_0$ steps (`warmup = 32, 39, 55, 65` steps; `15%` cooldown of $S_0$).
- `B_rep_3x`: **identical $U = 12 N_0$ unique window pool** repeated `3` epochs (per-epoch reshuffle), $S_3 = 3 S_0$ steps, identical `bs` and peak `lr` (`warmup = 97, 100, 100, 100` steps; `15%` cooldown of $S_3$).
- `C_fresh_1x`: $U = 36 N_0$ fresh unique tokens (`1` epoch), $S_3 = 3 S_0$ steps, **strictly identical `steps`, `warmup`, `cooldown`, `bs`, and `lr` to `B_rep_3x`**.

> **Schedule disclosure (Round-5 QA):** `train_exp34.py` used `warmup = min(100, round(0.05 * steps))` and `15%` cooldown of total steps. Therefore, `C_fresh_1x - B_rep_3x` isolates fresh unique tokens under a **100% identical** schedule (steps, warmup, cooldown, `bs`, `lr`), whereas `B_rep_3x - A_short_1x` measures extending training $3\times$ on repeated data under the scaled WSD schedule (steps + longer warmup/cooldown, not pure steps in isolation).

| Width ($N_0$) | `bs` / `lr` | `A_short` ($S_0$) | `B_rep3x` ($3S_0$) | `C_fresh` ($3S_0$) | **$\Delta_{\text{ext,rep}} = B - A$** (`95% CI`, neg) | **$\Delta_{\text{unique}} = C - B$** (`95% CI`, neg) | **Path Share (Rep / Fresh)** |
|---:|---|---:|---:|---:|---|---|---:|
| `96` (`0.332M`) | `12 / 6.8e-3` | `6.9676` (`SD .142`) | `6.4324` (`SD .004`) | `6.4088` (`SD .011`) | **`-0.5352`** (`[-0.7099, -0.3605]`, `5/5`, $p=0.0625$) | **`-0.0236`** (`[-0.0324, -0.0149]`, `5/5`, $p=0.0625$) | `95.8% / 4.2%` |
| `128` (`0.803M`) | `24 / 6.0e-3` | `6.8108` (`SD .026`) | `6.0826` (`SD .035`) | `6.0676` (`SD .024`) | **`-0.7282`** (`[-0.7693, -0.6871]`, `5/5`, $p=0.0625$) | `-0.0150` (`[-0.0540, +0.0240]`, `4/5`, $p=0.3125$) | `98.0% / 2.0%` |
| `160` (`1.510M`) | `32 / 5.4e-3` | `6.3807` (`SD .035`) | `5.6111` (`SD .040`) | `5.5947` (`SD .035`) | **`-0.7697`** (`[-0.8609, -0.6785]`, `5/5`, $p=0.0625$) | `-0.0163` (`[-0.0590, +0.0263]`, `3/5`, $p=0.3750$) | `97.9% / 2.1%` |
| `192` (`2.654M`) | `48 / 4.9e-3` | `6.0099` (`SD .049`) | `5.1890` (`SD .066`) | `5.1954` (`SD .055`) | **`-0.8209`** (`[-0.9543, -0.6875]`, `5/5`, $p=0.0625$) | `+0.0064` (`[-0.0689, +0.0816]`, `2/5`, $p=0.8125$) | `99.2% / 0.8%` |
| **Pooled (`20` pairs)** | — | — | — | — | **`-0.7135`** (`[-0.7801, -0.6469]`, **`20/20`**, exact $p = 1.91\times 10^{-6}$, MC $p<10^{-5}$) | **`-0.0121`** (`[-0.0295, +0.0052]`, `14/20`, exact $p = 0.1578$, MC $0.1591$) | **`98.3% [96.1%, 99.9%] / 1.7% [0.1%, 3.9%]`** |

- **Pre-cooldown constant-LR check:** $\Delta_{\text{ext,rep}} = -0.7134$ (`[-0.7824, -0.6443]`, `20/20`) vs.\ $\Delta_{\text{unique}} = -0.0034$ (`[-0.0239, +0.0171]`, `14/20`, $p = 0.738$).
- **Preregistered hypothesis verdicts (reported honestly):**
  - `H34A-1` (all 12 cells `SD < 0.03`): **NOT PASSED** (`max_cell_sd = 0.1422` at 648-step `w=96 A_short_1x`, dropping to `0.0043` at `1,944` steps).
  - `H34A-2` (extending training $3\times$ on repeated data reduces loss): **STRONGLY CONFIRMED** (`20/20` negative, exact $p = 1.91\times 10^{-6}$, path share **`98.3% [96.1%, 99.9%]`** under the scaled WSD schedule).
  - `H34A-3` (fresh unique tokens at 3 epochs): **NOT CONFIRMED** pooled (`-0.0121 [-0.0295, +0.0052]` nats, `14/20`, $p = 0.159$; note that this CI does not establish practical equivalence at a narrow margin, and `w=96` shows `-0.0236 [-0.0324, -0.0149]`, `5/5`, $p=0.0625$).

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

### Strictly Nested LOWO Cross-Tie OOS Prediction (Zero Selection Leakage) & Descriptive Continuous $c$ Profile

| Model / Estimator | $\hat{c}$ | Pooled Free-$E$ RMSE | Fixed-Comparator Cross-Tie RMSE | **Strictly Nested LOWO Cross-Tie RMSE** | **$B=1{,}000$ Unclustered Wild 95% CI on $c$** |
|---|---:|---:|---:|---:|---|
| **`c = 0.00` ($N_{\text{nonemb}}$)** | `0.0000` | `0.0177` | `0.0342` | **`0.0364`** | — |
| **`c = 0.04` (fixed comparator)** | `0.0400` | `0.0105` | `0.0185` | **`0.0205`** | — |
| **Continuous $\hat{c}$ (nested / profile)** | **`0.0576`** (profile) | **`0.0096`** | `0.0159` *(in-selection)* | **`0.0254`** *(inner $\hat{c} \in [0.0568, 0.0680]$)* | **`[0.0402, 0.0749]`** (free-$E$); `[0.0396, 0.0705]` (fixed-$E$) |
| **`c = 1.00` ($N_{\text{total}}$)** | `1.0000` | `0.1117` | **`0.2435`** (`7.13×` vs `c=0`) | **`0.2347`** (**`6.44×`** vs `c=0`; **`9.24×`** vs nested $\hat{c}$) | — |

- **Cluster-bootstrap & cross-architecture caveats (Round-5 QA):** Because `G = 5` widths provide only `2^5 = 32` width-sign states (and under `G`-level DOF scaling `sqrt(5/1) = 2.236` those 32 states span `[0.0000, 0.1340]`), only the unclustered wild CI (`[0.0402, 0.0749]`, ignoring width-level correlation) excludes `0`. Furthermore, because our dense Transformer (`Exp 24`/`29`) and causal-conv (`Exp 34B`) runs used different vocabularies/schedules, we report the small positive causal-conv estimate ($\hat{c} \approx 0.058$, nested OOS beaten by fixed `c=0.04`: `0.0205` vs `0.0254`) as descriptive evidence that $c=1$ fails severely (`6.44×`–`7.13×` vs $c=0$, `9.24×` vs nested $\hat{c}$, `H34B-1` PASS), without claiming a formally proved causal architecture interaction.

**TLDR-end:** [dark-matter: Exp 34] `90/90` RTX A4000 runs reconciled post Round-5 QA: Part 34A path-specific shift is `98.3% [96.1%, 99.9%]` from extending training $3\times$ on repeated $12 N_0$ tokens under the scaled WSD schedule (`-0.7135`, `20/20`, exact $p=1.91\times 10^{-6}$) vs `1.7% [0.1%, 3.9%]` from fresh tokens under strictly identical schedule (`-0.0121`, $p=0.158$); Part 34B causal-conv `c=1` fails `6.44×` vs `c=0` (`0.2347` vs `0.0364`) and `9.24×` vs nested continuous $\hat{c}$ (`0.0254`; fixed `c=0.04` `0.0205`), descriptive profile $\hat{c}=0.0576$ (unclustered wild CI `[0.0402, 0.0749]`, `G=5` 32-state caveat disclosed).
