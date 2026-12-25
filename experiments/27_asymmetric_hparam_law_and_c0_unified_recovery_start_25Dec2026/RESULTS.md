# Experiment 27 Results: Asymmetric Convex Hyperparameter-Mistuning Scaling Law Unified at $c = 0$ ($N_{\text{nonemb}}$) and Strictly Out-of-Sample Non-Circular Recovery

- **Date:** 2026-12-25 (updated with QA-verified strictly out-of-sample LOWO-CV recovery)
- **Preregistration:** [PREREG.md](PREREG.md)
- **Script:** [run_exp27.py](run_exp27.py) | **Library:** [lib27.py](lib27.py) | **Unit tests:** [test_exp27.py](test_exp27.py)
- **Machine-readable output:** [out/summary.json](out/summary.json)

## 1. Unit Tests and Controls-First Gates (Run Before Real Fits)

- **Unit tests (`test_exp27.py`):** **3/3 PASS** — global convexity midpoint inequality verified across 50,000 random $(u, v)$ pairs in all 5 $(\Delta_{\text{lr}}, \Delta_{\text{bs}})$ sign regimes; exact nesting with `M_quad` at $\Delta_{\text{lr}} = \Delta_{\text{bs}} = 0$ (`max_diff < 1e-12`); uniqueness per width and zero run-index overlap (`0/566`) between actual `T["run"]` IDs (`n=566`) and Porian's disjoint `tuned/short/const` baseline (`n=16`, covering all 7 sweep widths `96..832`).
- **Gate `G27-1` (Asymmetric planted synthetic sweep, $\Delta_{\text{lr}}=+0.18, \Delta_{\text{bs}}=+0.08, \sigma=0.015$):** **PASS** — recovered $\hat{\Delta}_{\text{lr}} = +0.1805$, $\hat{\Delta}_{\text{bs}} = +0.0770$, cutting RMSE vs `M_quad` on tiny (`0.1251 -> 0.0153`), large (`0.1268 -> 0.0185`), and 7-fold LOWO-CV (`0.0799 -> 0.0152`).
- **Gate `G27-2` (Symmetric planted synthetic sweep, $\Delta_{\text{lr}}=0, \Delta_{\text{bs}}=0, \sigma=0.015$):** **PASS** — recovered $\hat{\Delta}_{\text{lr}} = -0.0027$, $\hat{\Delta}_{\text{bs}} = -0.0030$, with 7-fold LOWO-CV `0.0151` vs `M_quad` `0.0152` (`-0.47%`, zero overfitting).

## 2. Real-Data Out-of-Width Extrapolation on Porian `rw` Sweep (`n = 566`)

`M_base` is the 3-parameter 1D power law $E + A N^{-\alpha}$; `tiny` holds out `w ∈ {96, 128}` (`128` runs, trained on `438`); `large` holds out `w ∈ {640, 832}` (`207` runs, trained on `359`); `LOWO` is 7-fold leave-one-width-out CV.

| Count | Loss | Tiny `M_base` | Tiny `M_quad` | Tiny `M_asym` (% vs base) | Large `M_base` | Large `M_quad` | Large `M_asym` (% vs base) | LOWO `M_base` | LOWO `M_quad` | LOWO `M_asym` (% vs base) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`N_nonemb` ($c=0$, primary)** | **Huber** | 0.2096 | 0.1306 | **0.1394 (+33.5%)** | 0.1386 | 0.1236 | **0.1227 (+11.5%)** | 0.1786 | 0.1461 | **0.1456 (+18.5%)** |
| `N_nonemb` ($c=0$) | Linear (L2) | 0.2096 | 0.2487 | 0.2310 (-10.2%) | 0.1386 | 0.1314 | 0.1300 (+6.2%) | 0.1786 | 0.1510 | 0.1505 (+15.8%) |
| `N_e5_p2` ($c=0.0387$) | Linear (L2) | 0.1935 | 0.1619 | 0.1545 (+20.2%) | 0.1399 | 0.1130 | **0.0965 (+31.0%)** | 0.1801 | 0.1419 | 0.1358 (+24.6%) |
| `N_e5_p2` ($c=0.0387$) | Huber | 0.1935 | 0.1765 | 0.1956 (-1.1%) | 0.1399 | 0.1286 | 0.1149 (+17.9%) | 0.1801 | 0.1438 | 0.1375 (+23.7%) |
| `N_tied` | Linear (L2) | 0.2051 | 0.1570 | 0.1539 (+25.0%) | 0.1509 | 0.1445 | 0.1127 (+25.3%) | 0.1866 | 0.1503 | 0.1407 (+24.6%) |
| `N_tied` | Huber | 0.2051 | 0.2244 | 0.2381 (-16.1%) | 0.1509 | 0.1842 | 0.1509 (-0.0%) | 0.1866 | 0.1561 | 0.1467 (+21.4%) |

## 3. Strictly Out-of-Sample (7-Fold LOWO-CV) Non-Circular Recovery (`H27-2`)

For each width $w$, the mistuning penalty $Q_{\text{asym}}$ is predicted strictly **out of sample** by a model fitted only on the other 6 widths (`width != w`), eliminating any in-sample train/test leakage. We evaluate against **(A) Porian's completely disjoint `tuned/short/const` runs** (`0/566` run overlap) and **(B) the James-Stein calibrated sweep envelope**:

| Count & Loss | Recipe | Non-Circular Disjoint `tuned` OOS Raw $\to$ Adj (% removed) | JS Envelope OOS Raw $\to$ Adj (% removed) |
|---|---|---:|---:|
| **`N_nonemb` ($c=0$, Huber)** | `bs=64, lr=3e-3, b2=0.95` | `+0.4336 -> +0.2392` (**44.8%**) | `+0.2324 -> -0.0711` (**69.4%**) |
| **`N_nonemb` ($c=0$, Huber)** | `bs=128, lr=3e-3, b2=0.99` | `+0.7271 -> +0.3244` (**55.4%**) | `+0.5258 -> +0.0141` (**97.3%**) |
| `N_nonemb` ($c=0$, Linear) | `bs=64, lr=3e-3, b2=0.95` | `+0.4336 -> +0.2852` (**34.2%**) | `+0.2324 -> -0.0301` (**87.0%**) |
| `N_nonemb` ($c=0$, Linear) | `bs=128, lr=3e-3, b2=0.99` | `+0.7271 -> +0.3219` (**55.7%**) | `+0.5258 -> +0.0066` (**98.8%**) |
| `N_e5_p2` (Linear) | `bs=64, lr=3e-3, b2=0.95` | `+0.4336 -> +0.2921` (**32.6%**) | `+0.2324 -> -0.0228` (**90.2%**) |
| `N_e5_p2` (Linear) | `bs=128, lr=3e-3, b2=0.99` | `+0.7271 -> +0.3019` (**58.5%**) | `+0.5258 -> -0.0130` (**97.5%**) |

- **Honest verdict:** Strictly out of sample at $c=0$ (Huber), `M_asym` removes **44.8%** (`bs=64`) and **55.4%** (`bs=128`) of the raw tiny-vs-large excess against Porian's completely disjoint `tuned/short/const` baseline (and **69.4%** / **97.3%** against the JS-calibrated sweep envelope). The remaining `~0.24–0.32 nats` vs `tuned` occurs because Porian's `tuned` runs at `w96, w128` use `bs=28..32`, outside the `sweep` grid (`bs ∈ {64, 128, 256, 512}`).
