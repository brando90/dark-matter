# Experiment 20 results (12-01-2026): the E5 count inside the additive joint (N, D) law

As of 12-01-2026. Status: finished, committed to main in d1d38a9 (12-01-2026). QA pass done (`QA_20.md` in this folder, 12-01-2026, `PASS WITH
FIXES`); its prose fixes are applied below and the "QA response" section at the bottom records the dispositions. No
number or verdict changed.

Run by Claude Code (Claude Agent SDK harness) with Claude Opus 5.5 (`claude-opus-5-5`), low reasoning effort, on host
`skampere1.stanford.edu`. The numbers below come from executed Python CPU fits (`controls.py`, `real_fits.py`,
`posthoc_g3.py`, `posthoc_bc_tpp5.py`), not from a model reading the data. Table numbers are printed by
`report_numbers.py` into `results/report_numbers.txt`; `check_results_md.py` (folder 19's strict checker, copied)
confirms that every number in every table row appears in the items that row cites. Prose numbers are not machine
checked. Most are in `report_numbers.txt` or the CSV/JSON files in `results/`; the few that come from upstream files
name their source where they appear (`../dm2_real_ladders/results/seed_sigma.csv`, the Porian pickle,
`chinchilla_model_parameters.csv`, E5 phase 1's `analysis.json` via this folder's `README.md`).

## Bottom line

**Verdict: `UNRESOLVED (control gate failed)`.** The preregistered control G3 failed on `porian_rw_ts`. Under a planted
`tied` truth, `e5_c` beat `tied` by at least 0.005 nats in 6 of 20 replicates, against a limit of 4. The other three
grids passed all three controls. A post hoc rerun with 200 fresh replicates gives 45 of 200 (0.225) on that grid and 0
of 200 on the other three. So the failure is a real property of the rw TS design, not an unlucky draw: on that grid a
largest-third win of 0.005 nats for `e5_c` does not tell the two counts apart. No real-data verdict is claimed.

Descriptively, the preregistered rule fails all three conditions:
- `e5_c` beats `tied` on 2 of 4 Porian clouds, where 4 of 4 were needed.
- The median gap to `tied_drop2` is +0.0153 nats, against a bar of +0.005.
- On Chinchilla, `e5_c` is +0.0090 nats worse than `tied`, against a bar of +0.002.

For the dark-matter question this splits three ways:
- **Porian TS (tuned, constant learning rate): the E5 count removes about three quarters of the 5M excess, but the
  tiny models are back within seed noise only on rw.** Fitted on widths >= 288 under the E5 count, the 5M model sits
  +0.0384 (rw) and +0.0438 (owt2) nats above the large-model joint curve, against +0.1617 and +0.1720 at the tied
  count. That is 0.62 seed sd on rw but still 3.55 seed sd on owt2 (item 63). Pooled over the four tiny widths the
  residual is -0.0011 and +0.0091, but that small pool is partly cancellation: widths 96 and 128 sit above the curve
  and width 160 below it (`results/reverse_residual.csv`). This score (c) has no control gate, and the 3 to 5 TS
  points per width come from one run each, so they share its noise.
- **Porian TS forecasting is better than `tied`, but not as good as dropping two sizes.** `e5_c` cuts the
  largest-third RMSE versus `tied` by 0.0311 (rw) and 0.0293 (owt2) nats, but stays 0.0117 and 0.0052 nats behind
  `tied_drop2`. The rw gain is on the grid whose control G3 failed: in the post hoc null run (planted `tied` truth,
  seed noise only) a gain of at least 0.0311 for `e5_c` occurred in 6 of 200 replicates, maximum 0.0421
  (`results/posthoc_g3.csv`), and its bootstrap interval resamples held-out sizes with the fit held fixed, not
  training noise. The owt2 grid passed G3 (largest null gain 0.0012 in 200). The pure non-embedding count (`c = 0`,
  inside neither E5 interval: M1 `[0.004845, 0.030552]`, M2 `[0.007238, 0.025568]`, from `README.md`) does as well as
  `tied_drop2` (+0.0007 and -0.0009).
- **Porian BC (base, cosine) and Chinchilla do not support the E5 count.** The additive law does not fit BC: in-sample
  RMSE is about 0.20 nats under every count, so BC forecasts are about 0.22 to 0.25 nats off whatever the count. On
  the 234 clean Chinchilla runs the 9 small architectures sit *below* the large-model joint curve under every count
  (no excess to remove), and `untied` forecasts best on the largest-third held-out sizes (0.0222 against 0.0262 for
  `tied`). That ranking does not hold in the rolling-origin backtests, where `tied` has a lower median than `untied`
  in all three bins (item 53).

## Control gate (preregistered; 20 replicates per truth per grid)

| grid | G1: e5_c beats tied on planted e5_c truth (need at least 16 of 20) | G2: median RMSE(e5_c) - RMSE(tied_drop2) on planted e5_c truth (need at most +0.005) | G3: false wins of at least 0.005 on planted tied truth (need at most 4 of 20) | grid result | items |
|---|---|---|---|---|---|
| porian_rw_bc | 19/20 | -0.0238 | 0/20 | PASS | 11 |
| porian_owt2_bc | 20/20 | -0.0289 | 0/20 | PASS | 12 |
| porian_rw_ts | 20/20 | -0.0156 | 6/20 | FAIL | 13 |
| porian_owt2_ts | 20/20 | -0.0162 | 0/20 | PASS | 14 |
| post hoc, porian_rw_ts, fresh replicates | | | 45/200 = 0.225 | not a gate | 22 |
| post hoc, the other three grids | | | 0/200 each | not a gate | 20, 21, 23 |

Planted truths are each variant's in-sample fit to every real point of the grid. That fit was the only real-data fit
made before the gate, and it scored nothing held out. Because the planted truths are the 5-parameter law itself, the
gate checks whether the held-out split can tell two counts apart. It cannot check whether the law fits the data. On BC it does
not (next sections), so passing the gate there does not validate the BC real-data comparison.

## Largest-third held-out sizes (primary score)

Pooled RMSE in nats over every held-out point. Porian: 10 training widths and 6 held-out widths (32 points on BC, 19 on
TS). Chinchilla: 28 training and 15 held-out architectures (79 runs).

| run cloud | e5_c | nonemb | tied | untied | tied_drop2 | items |
|---|---|---|---|---|---|---|
| porian_rw_bc | 0.2508 | 0.2535 | 0.2482 | 0.2462 | 0.2320 | 24 |
| porian_owt2_bc | 0.2411 | 0.2445 | 0.2406 | 0.2398 | 0.2220 | 27 |
| porian_rw_ts | 0.0431 | 0.0321 | 0.0742 | 0.0604 | 0.0314 | 30 |
| porian_owt2_ts | 0.0477 | 0.0415 | 0.0770 | 0.0630 | 0.0425 | 33 |
| chinchilla_clean234 | 0.0352 | 0.0354 | 0.0262 | 0.0222 | 0.0283 | 36 |

Paired differences with 1,000-draw bootstrap 95% intervals (held-out sizes resampled with all their points, same draws
for every variant):

| run cloud | RMSE(e5_c) - RMSE(tied) | RMSE(e5_c) - RMSE(tied_drop2) | RMSE(nonemb) - RMSE(tied_drop2) | items |
|---|---|---|---|---|
| porian_rw_bc | +0.0026 [-0.0079, +0.0167] | +0.0188 [-0.0001, +0.0406] | +0.0215 [+0.0006, +0.0466] | 26 |
| porian_owt2_bc | +0.0005 [-0.0148, +0.0197] | +0.0190 [-0.0027, +0.0357] | +0.0225 [-0.0020, +0.0441] | 29 |
| porian_rw_ts | -0.0311 [-0.0486, -0.0198] | +0.0117 [+0.0058, +0.0206] | +0.0007 [-0.0009, +0.0033] | 32 |
| porian_owt2_ts | -0.0293 [-0.0446, -0.0168] | +0.0052 [+0.0009, +0.0108] | -0.0009 [-0.0026, +0.0012] | 35 |
| chinchilla_clean234 | +0.0090 [+0.0045, +0.0137] | +0.0069 [+0.0036, +0.0103] | +0.0071 [+0.0038, +0.0106] | 38 |

Macro-RMSE (each held-out size weighted equally) is in items 25, 28, 31, 34 and 37. For the five main variants it gives
the same ranking as pooled RMSE on each of the five primary clouds. It does not on the check cloud `porian_owt2_bc99`:
pooled RMSE puts `e5_c` (0.2305) ahead of `tied` (0.2331), macro-RMSE puts `tied` (0.2187) ahead of `e5_c` (0.2196)
(items 42, 43).

## Preregistered pass/fail rule (descriptive only, because the gate failed)

| condition | needed | observed | holds | items |
|---|---|---|---|---|
| 1: e5_c below tied on the four Porian clouds, median improvement | 4/4 and at least 0.005 | 2/4 (rw_bc -0.0026, owt2_bc -0.0005, rw_ts +0.0311, owt2_ts +0.0293); median +0.0144 | no | 45 |
| 2: median RMSE(e5_c) - RMSE(tied_drop2) over the four Porian clouds | at most +0.005 | +0.0153 (+0.0188, +0.0190, +0.0117, +0.0052) | no | 46 |
| 3: chinchilla_clean234 RMSE(e5_c) - RMSE(tied) | at most +0.002 | +0.0090 | no | 47 |
| rule outcome, final verdict | | FAIL (condition 1, condition 2, condition 3); UNRESOLVED (control gate failed) | | 48 |

## Small-end reverse joint residual (fit on the large sizes, observed minus predicted, nats)

Porian: fit on widths >= 288 and score widths 96, 128, 160 and 224. Chinchilla: fit on `N_reported` >= 200M and score
the 9 architectures under 200M (37 runs). Folder 10's upper-80% rule selects the same 9 architectures
(`round(0.2 * 43) = 9`), so it is reported once. `tied_drop2` is left out of this table: here it only drops the two
smallest reference widths (the table entries are in items 56 to 62).

| run cloud | held-out sizes (points) | pooled e5_c | pooled nonemb | pooled tied | pooled untied | smallest size: e5_c / tied | items |
|---|---|---|---|---|---|---|---|
| porian_rw_ts | 4 (16) | -0.0011 | -0.0216 | +0.0535 | +0.0342 | +0.0384 / +0.1617 | 58 |
| porian_owt2_ts | 4 (16) | +0.0091 | -0.0127 | +0.0651 | +0.0445 | +0.0438 / +0.1720 | 59 |
| porian_rw_bc | 4 (26) | -0.2447 | -0.2714 | -0.1525 | -0.1764 | -0.3535 / -0.1703 | 56 |
| porian_owt2_bc | 4 (26) | -0.2656 | -0.2938 | -0.1937 | -0.2201 | -0.4215 / -0.2690 | 57 |
| chinchilla_clean234 | 9 (37) | -0.0460 | -0.0463 | -0.0315 | -0.0222 | -0.1306 / -0.0661 | 60 |

On TS the E5 count's 5M residual equals 0.62 seed sd on rw and 3.55 seed sd on owt2 (seed sd at width 96: 0.0619 and
0.0123; item 63). So the 5M model is back within seed noise on rw, but still about 3.5 seed sd high on owt2. The smallest
Chinchilla architecture in the clean set (57M reported in `../dm2_real_ladders/data/chinchilla_model_parameters.csv`,
`N_tied` 54,360,576 in `results/reverse_residual.csv`) has one run.

## Rolling-origin size backtests (training sizes k = 6 to m - 1)

Median per-entry RMSE in nats. Gain = RMSE(tied) - RMSE(e5_c); positive favours `e5_c`. `tied_drop2` needs `k >= 8`,
so it has fewer entries (3 of the 10 Porian entries at >= 10x).

| run cloud | bin | entries | median RMSE e5_c / tied / tied_drop2 | median gain (e5_c wins / losses) | items |
|---|---|---|---|---|---|
| porian_rw_ts | 3-10x | 20 | 0.0711 / 0.1256 / 0.0336 | +0.0525 (20 / 0) | 51 |
| porian_rw_ts | >=10x | 10 | 0.1676 / 0.2877 / 0.0564 | +0.1207 (10 / 0) | 51 |
| porian_owt2_ts | 3-10x | 20 | 0.0716 / 0.1296 / 0.0444 | +0.0512 (20 / 0) | 52 |
| porian_owt2_ts | >=10x | 10 | 0.1443 / 0.2769 / 0.0408 | +0.1231 (10 / 0) | 52 |
| porian_rw_bc | >=10x | 10 | 0.4123 / 0.4240 / 0.2777 | +0.0141 (7 / 3) | 49 |
| porian_owt2_bc | >=10x | 10 | 0.3842 / 0.3805 / 0.1700 | -0.0036 (4 / 6) | 50 |
| chinchilla_clean234 | 3-10x | 246 | 0.0329 / 0.0383 / 0.0456 | -0.0049 (114 / 132) | 53 |
| chinchilla_clean234 | >=10x | 142 | 0.0895 / 0.0553 / 0.0873 | -0.0410 (32 / 110) | 53 |

On TS, `nonemb` has a lower median than `e5_c` in every bin (>= 10x: 0.0979 on rw, 0.0824 on owt2), and `tied_drop2`
has the lowest median of the five variants in every TS bin. The only TS bin where the paired median favours `e5_c` over
`tied_drop2` is owt2 at 1-3x (-0.0013; `e5_c` ahead in 11 entries, behind in 8). All bins, including 1-3x, are in
items 49 to 55.

## In-sample fit quality (every point of each cloud; `tied_drop2` without its 2 smallest sizes)

`rmse_in` for `e5_c` and `tied` is over every point of the cloud. `tied_drop2` drops the 2 smallest sizes from both its
fit and its `rmse_in`, so its column covers fewer points: 88 of 100 on BC, 58 of 65 on TS, 228 of 234 on Chinchilla
(`n_points` in `results/full_fits.csv`).

| run cloud | rmse_in e5_c | rmse_in tied | rmse_in tied_drop2 | alpha e5_c / tied | beta e5_c / tied | items |
|---|---|---|---|---|---|---|
| porian_rw_bc | 0.2067 | 0.2046 | 0.2007 | 0.0927 / 0.2064 | 0.2203 / 0.2220 | 64 |
| porian_owt2_bc | 0.2019 | 0.1987 | 0.1904 | 0.1015 / 0.2160 | 0.2490 / 0.2510 | 65 |
| porian_rw_ts | 0.0351 | 0.0370 | 0.0303 | 0.0703 / 0.2749 | 0.2130 / 0.2124 | 66 |
| porian_owt2_ts | 0.0382 | 0.0401 | 0.0351 | 0.0711 / 0.2765 | 0.3097 / 0.3093 | 67 |
| chinchilla_clean234 | 0.0152 | 0.0144 | 0.0143 | 0.2951 / 0.3564 | 0.3565 / 0.3582 | 68 |

The BC residual RMSE of about 0.2 nats is about 3 to 107 times the seed sd: the width-96 sds are in item 63, and the
upper end is rw width 480 (sd 0.001928 in `../dm2_real_ladders/results/seed_sigma.csv`; 0.2067 / 0.001928 = 107). It
comes from the base-hyperparameter cosine runs at low tokens per parameter, which sit far above any power law in D (for
example, on `porian_rw_bc` width 576 has loss 5.90 at 1.16 tokens per tied parameter against 3.37 at 74; these raw
points are read from the Porian pickle through `e20lib.load_cloud` and are not saved under `results/`). On BC the E5
and non-embedding fits also put `E` at its bound of 0. In the TS fits under the E5 count, the parameter exponent falls
to about 0.07 (0.27 on rw and 0.28 on owt2 under `tied`).

## Sensitivity and check variants (report only)

| table entry | RMSE(variant) - RMSE(tied) | RMSE(variant) - RMSE(tied_drop2) | items |
|---|---|---|---|
| porian_rw_ts, e5_c_lo (M1 lower end, c 0.004845) | -0.0388 [-0.0612, -0.0246] | +0.0040 [+0.0011, +0.0083] | 32, 73 |
| porian_rw_ts, e5_c_hi (M1 upper end, c 0.030552) | -0.0236 [-0.0368, -0.0149] | +0.0192 [+0.0105, +0.0321] | 32, 73 |
| porian_owt2_ts, e5_c_lo | -0.0357 [-0.0546, -0.0204] | -0.0012 [-0.0028, +0.0009] | 35 |
| porian_owt2_ts, e5_c_hi | -0.0225 [-0.0344, -0.0129] | +0.0120 [+0.0047, +0.0212] | 35 |
| porian_rw_ts, e5_c_m2 (c 0.015667) | -0.0316 [-0.0495, -0.0202] | +0.0111 [+0.0054, +0.0198] | 32, 73 |
| chinchilla_clean234, e5_c_emb2x | +0.0088 [+0.0044, +0.0134] | +0.0067 [+0.0035, +0.0099] | 38 |
| chinchilla_clean234, e5_c_m2 | +0.0090 [+0.0045, +0.0138] | +0.0069 [+0.0037, +0.0103] | 38 |
| porian_rw_bc99 (99 runs), e5_c | +0.0017 [-0.0119, +0.0200] | +0.0124 [-0.0075, +0.0316] | 41, 73 |
| porian_owt2_bc99 (99 runs), e5_c | -0.0026 [-0.0202, +0.0135] | +0.0113 [-0.0140, +0.0253] | 44, 73 |

The c values in the first column are the preregistered constants (`e20lib.py`). Inside the E5 phase 1 interval, lower c
forecasts the TS clouds better at every step, and the lower end matches `tied_drop2` on owt2. Neither Chinchilla
sensitivity count moves the Chinchilla result by more than about 0.0003 nats: `e5_c_emb2x` moves pooled RMSE from
0.0352 to 0.0349 (unrounded change 0.000218, `results/largest_third.csv`) and macro-RMSE from 0.0494 to 0.0491 (items
36, 37); `e5_c_m2` moves neither at four decimals.

## Post hoc (not preregistered, no verdict): BC with D / N_tied of at least 5

| run cloud | points | rmse_in e5_c / tied | largest-third RMSE e5_c / tied / tied_drop2 | items |
|---|---|---|---|---|
| porian_rw_bc_tpp5 | 66 | 0.1031 / 0.0990 | 0.1456 / 0.1447 / 0.1051 | 71 |
| porian_owt2_bc_tpp5 | 66 | 0.0931 / 0.0878 | 0.1346 / 0.1608 / 0.1037 | 72 |

Dropping the short BC runs halves the misfit but does not remove it. `tied_drop2` still has the lowest largest-third
RMSE of the five main variants on both clouds, and `e5_c` trails it by +0.0404 (rw) and +0.0309 (owt2) nats (items 71,
72).

## Run record

| quantity | value | items |
|---|---|---|
| software checks (`test_e20lib.py`) | 16 PASS, 0 FAIL; TS clouds equal folder 19's design files to 1.989e-16 and 2.431e-16 relative | 1, 2, 3 |
| host and workers | skampere1.stanford.edu; 4 workers, BLAS threads 1 (software versions in the paragraph below) | 5 |
| preregistered README hash | identical when recorded by controls.py, by real_fits.py and now | 74 |
| controls stage | wall 11.1 s, CPU 35.1 s, 488 fits | 6 |
| real-fit stage | wall 17.4 s, CPU 45.5 s, 620 fits | 7 |
| post hoc stages | G3 rerun CPU 168.4 s (2400 fits); BC check CPU 15.9 s (30 fits) | 8, 9 |
| total CPU | 264.8 s = 0.074 CPU-core-hours, against a planned 0.4 | 10 |

UTC start and end times and the SHA-256 of every input are in `results/run_environment.json` (items 6 to 9 give the
times). That includes the hash of the preregistered `README.md`, which `controls.py` recorded before its first fit (item
74). Software: Python 3.12.3, numpy 2.2.6, scipy 1.17.1, pandas 3.0.2 (item 5); the repository pins Python 3.11.

There is no `results/run_log.txt`: the stage order is recorded only by those UTC times (controls 18:54:52 to 18:55:03,
real fits 18:55:58 to 18:56:15) and the file times, and raw stdout/stderr of the fit runs was not saved. `e20lib.py`
was edited at 18:57:51 UTC, after the real fits and before `posthoc_bc_tpp5.py`, to add the two post hoc
`porian_{rw,owt2}_bc_tpp5` clouds. `e20lib.py` is not among the hashed inputs, and `results/test_e20lib.txt` predates
that edit. The QA reviewer re-executed the edited library in memory and found zero change in the saved `full_fits.csv`,
`controls.csv` and `posthoc_g3.csv` rows and 16 PASS, 0 FAIL on `test_e20lib.py` (`QA_20.md`, finding 6).

Rerun note: the `python3 -P` commands in `README.md` work on the run host only because its `PYTHONPATH` ends in `:`,
which puts the working directory on `sys.path`. `-P` drops the script directory, and the scripts do not add it before
`import e20lib`, so in a clean shell they fail with `ModuleNotFoundError`. Rerun from this folder with
`PYTHONPATH=. python3 -P <script>` (or without `-P`). The preregistered `README.md` is left byte-identical so that its
recorded SHA-256 still matches.

## Caveats

1. The folder was uncommitted while the fits ran (it was committed afterwards, d1d38a9), so the only record that the preregistration came before the fits is the README hash in
   `run_environment.json` and the stage times. The README was not edited after the controls ran (item 74).
2. The gate tests the ability to tell two counts apart under a correctly specified law. It does not test misfit, and
   BC is misfit.
3. Porian clouds share architecture and widths: rw and owt2 differ only in data, and BC and TS reuse the same widths.
   The four clouds are not independent evidence.
4. The bootstrap intervals resample 6 held-out sizes (15 on Chinchilla), so they are coarse. They resample targets, not
   fits.
5. Chinchilla rows are figure reconstructions with `D = FLOP / (6 N_source)` (folder 18), not training logs.
6. `e5_c` takes c from E5 phase 1 only. Phase 2 (still running on Sherlock, not used here) could move c.
7. TS points from one run share its noise (5 slices per width), so the per-point noise is not independent.

## Files

`README.md` (preregistration), `e20lib.py`, `test_e20lib.py`, `controls.py`, `real_fits.py`, `posthoc_g3.py`,
`posthoc_bc_tpp5.py`, `report_numbers.py`, `check_results_md.py`. Outputs in `results/`: `controls.csv`,
`control_truths.csv`, `gate.json`, `posthoc_g3.{csv,json}`, `full_fits.csv`, `largest_third.csv`,
`largest_third_predictions.csv`, `rolling_entries.csv`, `rolling_bins.csv`, `reverse_predictions.csv`,
`reverse_residual.csv`, `posthoc_bc_tpp5_{full,largest_third,reverse}.csv`, `verdict.json`, `run_environment.json`,
`test_e20lib.txt`, `report_numbers.txt`.

## Next steps (graded)

1. **High value, cheap:** redo the gate's G3 on rw TS with the noise scale made explicit. The 45 of 200 rate shows
   that the 0.005 nat bar is below the noise floor of that grid. A pre-registered bar scaled to the grid's own null
   spread would make the TS question decidable.
2. **High value:** when E5 phase 2 lands, rerun with its c. The TS clouds prefer c at or below E5's lower end, so a
   phase 2 c near 0.005 would close most of the gap to `tied_drop2`.
3. **Medium:** BC needs a law that fits short cosine runs (the joint law misfits them by about 0.2 nats) before any
   count comparison there means anything.
4. **Low:** Chinchilla shows no small-end excess in the clean joint law, so it cannot test whether the E5 count
   removes an excess. It does test whether the count harms joint forecasting, and there the preregistered no-harm check
   (condition 3) fails at +0.0090 nats.

Ran as: Claude Code (Claude Agent SDK harness), model Claude Opus 5.5 (`claude-opus-5-5`), low reasoning effort, host
skampere1.stanford.edu, Python CPU fits.

## QA response (12-01-2026)

As of 12-01-2026. `QA_20.md` (Gemini 4 Carbon, Antigravity harness) findings 1 to 8 and the `results.md` half of
finding 9 are applied above as prose fixes; no number, table entry or verdict changed, and nothing was re-run.
Findings not applied as written, one line each:
- Finding 7 (fix the rerun commands in `README.md`) and finding 9 (replace `holdout` in `README.md`): not applied to
  `README.md`, because it is the preregistration and its SHA-256 recorded by `controls.py` and `real_fits.py` is the
  only evidence of the order of work; the corrected rerun command is in the Run record section instead.
  `report_numbers.py` now puts its own folder on `sys.path` before `import e20lib`, so it runs under `-P` in a clean
  shell (its output is byte-identical to `results/report_numbers.txt`); `controls.py` and `real_fits.py` are left as
  run.
- Finding 2 (prose numbers missing from `results/`): fixed by naming each upstream source in place, not by extending
  `report_numbers.py`, which would have meant regenerating `report_numbers.txt`.
- Finding 5's 97.5th percentile of the null gain (0.03160) is not reproduced: pandas' default linear quantile of the
  200 `posthoc_g3.csv` rows gives 0.0343; the 6 of 200 count and the 0.0421 maximum do match, and only those are used.
- Finding 9 (`HELPER_PROMPT.md` in the repository root): left in place and not staged.

TLDR-end: [dark-matter: exp 20] UNRESOLVED (control gate failed: rw TS G3 6/20, post hoc 45/200). Descriptively, the E5
count inside the additive joint law cuts the tiny Porian TS models' excess over the large-model curve by about three
quarters (5M residual +0.04 against +0.16 to +0.17 tied; within seed noise on rw, still 3.55 seed sd high on owt2) and
cuts TS forecast RMSE by about 0.03 nats against tied (the rw gain on a grid whose control failed), but trails
tied_drop2 (median gap +0.0153 over the four Porian clouds), does not fit BC, and loses to tied on Chinchilla
(+0.0090), so all three rule conditions would fail.
