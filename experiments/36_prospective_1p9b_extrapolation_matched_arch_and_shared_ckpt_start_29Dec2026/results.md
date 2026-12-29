# Experiment 36 Live Results: Realistic Correlated-Branch Calibration (`n_rep=200`), Prospective Billion-Scale (`1.40B` / `1.90B`) Extrapolation, Shared-Checkpoint Fixed-Warmup Data Repetition (`36` Endpoints), and Matched `7`-Width Dense-vs-Causal-Conv Interaction (`84` Runs)

**Status:** RUNNING (started 12-29-2026 13:42 CST; `PREREG.md` frozen on `origin/main` at commit `18b935f` prior to execution)
**Last updated:** 12-29-2026 15:24 CST
**Preregistration:** [PREREG.md](PREREG.md) (`18b935f`)

## Phase Table

| Phase | Scope | Target Count | Status |
|---|---|---:|---|
| 0. Pre-registration | Commit & push `PREREG.md` (with OSF/AsPredicted draft & ICML 2027 form answer) before execution | 1 / 1 (`18b935f`) | DONE |
| 1. Pillar 36A | Realistic heteroskedastic + $3\times 3$ correlated-branch calibration (`DGP-35` & `DGP-Porian`) | 200 / 200 replicates | DONE (`out/part_a_b.json`) |
| 2. Pillar 36B | Prospective unseen-scale extrapolation: OpenLM `1.40B` (`3` corpora, `98` ckpts), StripedHyena `1.90B` (`26` runs, `14` scales), `E5` P1$\to$P2, Porian `w<=480 -> tuned/large` | 4 / 4 sub-studies | DONE (`out/part_a_b.json`) |
| 3. Pillar 36C-1 | Shared-checkpoint, fixed-`100`-warmup, matched-`120`-cooldown data-repetition uniform `bfloat16` runs (`skampere3` `AMD-EPYC-9565-AVX512-bfloat16`) | 4 / 12 trunks (`12 / 36` endpoints; `w=64` 4/4 DONE; `w=96,128` 8 trunks in final branch) | IN PROGRESS (`w=64` 4/4: $\bar{\Delta}_{\mathrm{steps}} = -0.4617$, $\bar{\Delta}_{\mathrm{uniq}} = -0.0202$, `95.8%` step share) |
| 4. Pillar 36C-2 | Matched `7`-width exact-cubic (`w=32..128`, $G=7$, $128$ states) `dense` vs. `causal_conv` $\times$ `{tied, untied}` $\times$ `3` paired seeds (`AMD-EPYC-9565-AVX512-bfloat16`) | 72 / 84 runs done (`100%` of `d=2,3,4,5,6,7` DONE; final `12/12` `d=8` runs in final steps) | IN PROGRESS |
| 5. Verification & QA | `pytest` (`test_exp36.py`), ICML 2027 `<=8p` PDF, `mega_tech_report.pdf`, Ranked `README.md`, Companion Google Doc, Dual-Family QA | All gates | PENDING |

## Verified Milestone Results Landed So Far (Pillars 36A & 36B — `out/part_a_b.json`)

### 1. Pillar 36A: Realistic Empirical Correlated-Branch & Heteroskedastic Calibration (`n_rep = 200`, `B = 199`)
- **`H36A-1` (Primary Null Nested LRT Calibration at $\Delta_{\mathrm{true}} = 0$): PASS (`true`).**
  - **DGP-35 (`8` widths $\times$ `3` WSD budgets, empirical $3\times 3$ within-width shared-trunk covariance $\hat{\Sigma}_w$, mean cross-budget correlation $\bar{r} = 0.6995$):** Whole-width wild-cluster nested LRT rejects **`13/200 = 6.5%`** ($p = 0.204$ vs. nominal `5%`), whereas unclustered i.i.d. wild-bootstrap nested LRT severely over-rejects at **`44/200 = 22.0%`** ($p = 9.23\times 10^{-17}$).
  - **DGP-Porian (`rw` TS empirical per-width heteroskedasticity + within-width AR(1) $\rho = 0.7$):** Whole-width wild-cluster nested LRT rejects **`6/200 = 3.0%`** ($p = 0.938$), whereas unclustered i.i.d. wild-bootstrap nested LRT rejects **`25/200 = 12.5%`** ($p = 2.61\times 10^{-5}$).
- **`H36A-2` (Exact-Margin Profile-LRT Test Inversion at $\Delta_{\mathrm{true}} = \Delta_0$): HONEST PARTIAL / MODEST OVER-REJECTION DISCLOSED (`false`).**
  - Width clustering cuts unclustered i.i.d. test-inversion false rejection nearly in half (`21.0% -> 11.5%` on DGP-Porian at $\Delta_0 = 0.05$; `23.0% / 25.5% / 24.5% -> 11.0% / 13.5% / 13.5%` on DGP-35 at $\Delta_0 \in \{0.05, 0.20, 0.44\}$), yielding **`86.5%–89.0%` empirical lower-confidence coverage** (vs. nominal `95%`, and `74.5%–79.0%` unclustered) due to nuisance-slope $(\alpha, \gamma)$ re-estimation across finite $G = 8$--$16$ heteroskedastic width clusters.

### 2. Pillar 36B: Prospective Billion-Scale (`1.40B` & `1.90B`) Unseen-Scale Extrapolation
- **Zero Second-Term ("Dark Matter") Extrapolation Gain Across All Billion-Scale Ladders:**
  - **OpenLM (`98` cosine-cooled checkpoints across `RefinedWeb`, `C4`, `RedPajama`, `11M -> 1.40B`, $1{,}393.8\times$ $N_0$ span):** Whole-scale wild-cluster LRT fails to reject 1-term on all 3 corpora ($B_2 = 0.0$, $p_{\mathrm{tol}} = 1.000$ at $c=0$; $p = 0.567$--$0.647$ at $c=1$; cluster $\Delta_{\mathrm{inv},95} = 0.01$ nats). Adding a second power-law term leaves held-out RMSE unchanged to 5 decimal places on both Split A (`<= 154M -> 411M + 1.40B`, $n=26$: `0.09904` vs. `0.09904` at $c=0$, `0.07467` vs. `0.07467` at $c=1$) and Split B (`<= 411M -> 1.40B`, $n=3$: `0.02112` vs. `0.02111` at $c=1$).
  - **StripedHyena (`26` gated long-convolution hybrid IsoFLOP runs across `14` scale tags, `103.9M -> 1.904B`):** Whole-scale wild-cluster LRT does not reject 1-term ($T = 0.3406, p = 0.058$ at $E \ge 1.0$; $T = 0.4553, p = 0.084$ at $E \ge 0.0$; cluster bound $\Delta_{\mathrm{inv},95} = 0.32$ nats). Prospectively training on `<= 0.66B` (`18` runs) and extrapolating to `8` unseen `0.76B–1.90B` runs gives **1-term RMSE `0.1239` (bias `+0.0033`) vs. 2-term `0.1226` (bias `+0.0197`, sign-flip $p = 0.750$, $p_{\mathrm{Holm}} = 0.750$)**.
- **Honest Parameter-Accounting Regime Boundary (`Porian` vs. Sub-Million-Body Single-Vocab `OpenLM`):**
  - On **Porian TS (`rw` + `owt2`, `w <= 384 -> unseen w ∈ {480..1504}`, `74` held-out runs up to `~901M`)**, 1-term $c=0$ beats 1-term $c=1$ (`0.1176` vs. `0.1855` RMSE, $p = 5.0\times 10^{-6}$, $p_{\mathrm{Holm}} = 2.0\times 10^{-5}$; while 2-term $c=1$ reaches `0.0520` by fitting Theorem 1's embedding-induced second term), and on Porian's `359` sweep runs (`w <= 480`) predicting `8` disjoint `tuned` large runs (`w ∈ {576..1504}`), $M_{\mathrm{asym}}(c=0,\text{Huber})$ optimal envelope achieves `0.1388` RMSE vs. uncalibrated $M_{\mathrm{base}}(c=0)$ `0.2334` and $M_{\mathrm{base}}(c=1)$ `0.3110`.
  - Conversely, on **OpenLM** (single fixed `V=50,432` untied arm whose `11M` run is `91.6%` embeddings [`0.885M` body vs. `9.683M` embeddings] and budgeted in multiples of $N_{\mathrm{total}}$) and on **`E5` Phase-1 $\to$ Phase-2** (where $D = 20 N_{\mathrm{ref}}$ induces a $5.45\times$ $D/N_0$ gradient), 1-term $c=1$ outperforms 1-term $c=0$ (`0.0747` vs. `0.0990` on OpenLM Split A, $p_{\mathrm{Holm}} = 0.175$; `0.0211` vs. `0.1115` on `1.40B` Split B; `0.0242` vs. `0.0981`/$0.1163$ on E5 multi-budget).

**TLDR-end:** [dark-matter: Exp 36] Pillars 36A (`n_rep=200` realistic calibration) and 36B (`1.40B` OpenLM & `1.90B` StripedHyena prospective extrapolation) completed and verified in `out/part_a_b.json`; Pillar 36C (`120` uniform `AMD-EPYC-9565-AVX512-bfloat16` endpoints across `32` parallel shards) running on `skampere3`.
