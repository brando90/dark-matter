# Experiment 21 (12-01-2026): width random-effects nested joint-law test, rw and owt2, TS and BC, three counts, results

**Doc link:** <https://github.com/brando90/dark-matter/blob/main/experiments/21_clustered_nested_joint_lrt_rw_owt2_counts_start_01Dec2026/results.md>

As of 12-01-2026. Status: **DONE 12-01-2026**; QA (`QA_21.md`, PASS WITH FIXES) applied 12-01-2026; folder committed to main in d1d38a9 (12-01-2026). **Addendum 12-01-2026 (later, after d1d38a9): boundary controls at the real fitted E = 0 shape, see the section below; they update the label of the TS e5_c non-detection.**

**Status sentence (copy-ready):** All 12 design grids passed the 100-replicate gates. Mechanical output of the preregistered rule: **CLEARED BY CORRELATION + E5 COUNT**. Substantively the result is **unresolved on TS**: the width random effect is estimated at exactly zero on every real TS ladder, so the correlation step leaves owt2 TS tied detected (p 0.021978). Switching owt2 TS to the e5_c count moves it to non-detection (p 0.236763), but only after the TS e5_c joint fit collapses to its E = 0 boundary (alpha 0.0556); the boundary controls added 12-01-2026 are in the addendum sentence below.

**Addendum status sentence (12-01-2026, boundary controls at each grid's real fitted law):** On owt2 TS e5_c the test passes both boundary gates at the real E = 0 shape (rho 0): size 1 of 40 (95% Wilson 0.00 to 0.13), power 18 of 20 at +0.30 nats (Wilson 0.70 to 0.97) and 4 of 20 at +0.10 (Wilson 0.08 to 0.42), so its non-detection (p 0.236763) reads as no fast term detected at that stated power: a +0.30 nat term at width 96 would usually, not always, have been detected; a +0.10 term would mostly not. On rw TS e5_c the test is underpowered at +0.30 nats (power 2 of 20, Wilson 0.03 to 0.30), so its non-detection (p 0.567433) leaves rw TS e5_c unresolved. The gates are per grid; the pair does not pass them jointly. The mechanical rule output is unchanged.

**Collaborator message:** Folder 19's owt2 fast N term (p about 0.03 at the tied count) is no longer detected once embeddings are counted as E5 measured (1.66% of a body parameter): p 0.237 on owt2 TS and 0.567 on rw TS. Porian's independent cosine runs show no fast term under any count. Read this as non-detection, not removal, for three reasons. First, the within-width correlation that folder 19 worried about is not a random intercept on the real TS ladders, where the estimate is 0. (owt2 BC estimates icc_hat 0.052 to 0.203.) Second, the TS e5_c joint fit puts E at 0 with alpha about 0.05, a regime the 100-replicate gates did not simulate (the 12-01-2026 boundary controls did: owt2 TS e5_c power 18 of 20 at +0.30 and 4 of 20 at +0.10; rw TS e5_c power 2 of 20 at +0.30). Third, power at +0.10 nats under e5_c is only 26 of 50 (owt2 TS) in the earlier gates.

Numbers come from executed Python CPU fits (numpy and scipy on skampere1), not from a model reading or estimating them. Every number in a table below is printed by `report_numbers.py` from the saved files in `results/` (`results/report_numbers.txt`, item numbers in the last column) and checked by `check_results_md.py`.

## Bottom line

Preregistered rule output (mechanical): **CLEARED BY CORRELATION + E5 COUNT** (item 106). Substantive verdict: **unresolved on TS.** A width random effect of 0 does not clear owt2 TS tied (p 0.021978). The owt2 TS e5_c non-detection (p 0.236763) sits at an uncalibrated E = 0, alpha = 0.0556 boundary fit. BC shows no detection under any count (p 1.000000). G1 to G3 passed on all 12 (dataset, schedule, count) grids (items 81 to 92), so no grid was refused. Every gated e5_c test gives p > 0.05, and no (dataset, schedule) gives p <= 0.05 at both tied and e5_c (items 95, 98, 100, 103, 106).

How to read that verdict:

1. **The correlation step did not clear owt2.** On every real TS ladder the method-of-moments between-width variance is exactly 0 (icc_hat 0.000; items 93 to 96, 100, 101), so the width-RE bootstrap there *is* folder 19's independent bootstrap, run with a different seed. owt2 TS tied gives width-RE p 0.021978 and independent p 0.037962 here, and folder 19's own seed reproduces its p 0.034965 exactly (items 93, 105). All three are below 0.05. Their spread is Monte Carlo error from 1000 draws (binomial standard error about 0.005 at p of 0.03). Folder 19's sensitivity value 0.121756 came from *imposing* rho = 0.5. The real residuals show no width-shared offset, although sigma_hat is still 9.512 times the seed sd (item 93). Whatever the excess scatter is, it is not a per-width intercept.
2. **The E5 count moves owt2 TS from detection to non-detection.** Changing tied to e5_c on owt2 TS moves T from 4.652 to 0.400 and the width-RE p from 0.021978 to 0.236763. The fitted fast term at width 96 falls from 0.194 to 0.042 nats, below the 0.05 threshold (items 93, 100). This is non-detection, not removal. M1 collapses to its E = 0 bound (point 3), and power at +0.10 nats is 26 of 50 (item 55). On rw TS, which folder 19 never fitted, the tied count already gives no detection (p 0.239760), and e5_c gives p 0.567433 (items 94, 95).
3. **The E5 joint fit sits on a boundary.** Under e5_c and nonemb on TS, the M1 fit has E = 0.0000 and alpha about 0.05, against E about 1.81 to 1.83 and alpha 0.17 to 0.21 under tied (items 93 to 96, 100, 101). The near-zero alpha with E = 0 lets A n^-alpha act almost like a logarithm, which can absorb small-end curvature. The gate controls used E = 2, alpha = 0.6, so the test's power was **not** shown at the e5_c real-fit shape. The rule's word "cleared" therefore means only that no fast term is detected once the TS e5_c joint law takes this boundary shape. It does not show that the e5_c count makes the ladder a clean two-exponent joint law, and it does not rule out a 0.1 to 0.2 nat fast term.
4. **BC (59 independent cosine runs): T = 0.000, p = 1.000000 under every count on both datasets** (items 97 to 99, 102 to 104). M2 never improves on M1, so the independent-run grid gives no sign of a fast term even at the tied count. On BC, sigma_hat is 19.650 to 26.974 times the seed sd, and that sd was measured on the tuned recipe, not on BC (items 97 to 99, 102 to 104).

## Gates (100 replicates each, B = 200 width-RE draws, detect = p <= 0.05)

Rules: G1 null with independent noise <= 10 of 100; G2 null with rho 0.5 within a width <= 10 of 100; G3 planted +0.30 (N_c / N_c_min)^-1.4 with rho 0.5 >= 80 of 100.

| Dataset | Schedule | Count | G1 null_indep | G2 null_corr05 | G3 fast03_corr05 | Gated in | Items |
|---|---|---|---|---|---|---|---|
| rw | TS | tied | 3 of 100 | 9 of 100 | 98 of 100 | yes | 81 |
| rw | TS | e5_c | 4 of 100 | 7 of 100 | 95 of 100 | yes | 82 |
| rw | TS | nonemb | 0 of 100 | 5 of 100 | 91 of 100 | yes | 83 |
| rw | BC | tied | 4 of 100 | 5 of 100 | 100 of 100 | yes | 84 |
| rw | BC | e5_c | 6 of 100 | 3 of 100 | 90 of 100 | yes | 85 |
| rw | BC | nonemb | 5 of 100 | 7 of 100 | 95 of 100 | yes | 86 |
| owt2 | TS | tied | 3 of 100 | 4 of 100 | 100 of 100 | yes | 87 |
| owt2 | TS | e5_c | 1 of 100 | 8 of 100 | 100 of 100 | yes | 88 |
| owt2 | TS | nonemb | 0 of 100 | 3 of 100 | 98 of 100 | yes | 89 |
| owt2 | BC | tied | 6 of 100 | 2 of 100 | 99 of 100 | yes | 90 |
| owt2 | BC | e5_c | 3 of 100 | 7 of 100 | 100 of 100 | yes | 91 |
| owt2 | BC | nonemb | 4 of 100 | 7 of 100 | 96 of 100 | yes | 92 |

The closest call is rw TS tied G2 at 9 of 100 (Wilson 0.05 to 0.16) against a limit of 10 (item 10). Under rho 0.5 the estimator recovers icc_hat with a median of 0.472 (item 10), so the random effect is detected when it is there. With 100 replicates rw now has a verdict on power: G3 is 98 of 100 at the tied count, against folder 19's 15 of 20 at +0.1 (items 11, 81).

## Real-data stage (gated; B = 1000 per test)

| Dataset | Schedule | Count | T | Width-RE p | Independent p | icc_hat | sigma_hat / seed sd | Fast term at width 96, nats | M1 E | M1 alpha | Items |
|---|---|---|---|---|---|---|---|---|---|---|---|
| owt2 | TS | tied | 4.652 | 0.021978 | 0.037962 | 0.000 | 9.512 | 0.194 | 1.8125 | 0.2069 | 93 |
| owt2 | TS | e5_c | 0.400 | 0.236763 | 0.213786 | 0.000 | 9.276 | 0.042 | 0.0000 | 0.0556 | 100 |
| owt2 | TS | nonemb | 0.000 | 1.000000 | 1.000000 | 0.000 | 9.307 | 0.000 | 0.0000 | 0.0546 | 101 |
| rw | TS | tied | 1.306 | 0.239760 | 0.241758 | 0.000 | 10.945 | 0.255 | 1.8347 | 0.1682 | 94 |
| rw | TS | e5_c | 0.018 | 0.567433 | 0.577423 | 0.000 | 11.108 | 0.051 | 0.0000 | 0.0499 | 95 |
| rw | TS | nonemb | 0.000 | 1.000000 | 1.000000 | 0.000 | 11.265 | 0.000 | 0.0000 | 0.0492 | 96 |
| owt2 | BC | tied | 0.000 | 1.000000 | 1.000000 | 0.052 | 19.650 | 0.000 | 2.0908 | 0.3559 | 102 |
| owt2 | BC | e5_c | 0.000 | 1.000000 | 1.000000 | 0.162 | 20.836 | 0.000 | 1.2763 | 0.1226 | 103 |
| owt2 | BC | nonemb | 0.000 | 1.000000 | 1.000000 | 0.203 | 21.335 | 0.000 | 0.8854 | 0.0954 | 104 |
| rw | BC | tied | 0.000 | 1.000000 | 1.000000 | 0.000 | 26.122 | 0.000 | 2.4715 | 0.4153 | 97 |
| rw | BC | e5_c | 0.000 | 1.000000 | 1.000000 | 0.000 | 26.782 | 0.000 | 2.0790 | 0.1888 | 98 |
| rw | BC | nonemb | 0.000 | 1.000000 | 1.000000 | 0.000 | 26.974 | 0.000 | 1.9949 | 0.1710 | 99 |

Both laws are additive: E + A n^-alpha + B d^-beta, plus C n^-gamma in M2, never multiplicative.

### Which step changed owt2 (owt2 TS, side by side)

| Test | p | Items |
|---|---|---|
| tied, independent bootstrap, folder 19's seed (reproduction) | 0.034965 | 105 |
| tied, independent bootstrap, this folder's seed | 0.037962 | 93 |
| tied, width-RE bootstrap (tau2_hat 0.000, so identical in law to the line above) | 0.021978 | 93 |
| e5_c, width-RE bootstrap | 0.236763 | 100 |

## Descriptive MDE curve (50 replicates each, rho 0.5 unless noted, non-blocking)

| Dataset | Schedule | Count | +0.20 detected | +0.10 detected | null at rho 0.8, false detections | Items |
|---|---|---|---|---|---|---|
| rw | TS | tied | 42 of 50 | 24 of 50 | 4 of 50 | 12, 13, 14 |
| rw | TS | e5_c | 28 of 50 | 15 of 50 | 3 of 50 | 18, 19, 20 |
| rw | TS | nonemb | 29 of 50 | 9 of 50 | 1 of 50 | 24, 25, 26 |
| rw | BC | tied | 40 of 50 | 20 of 50 | 2 of 50 | 30, 31, 32 |
| rw | BC | e5_c | 33 of 50 | 18 of 50 | 1 of 50 | 36, 37, 38 |
| rw | BC | nonemb | 31 of 50 | 18 of 50 | 1 of 50 | 42, 43, 44 |
| owt2 | TS | tied | 50 of 50 | 36 of 50 | 2 of 50 | 48, 49, 50 |
| owt2 | TS | e5_c | 48 of 50 | 26 of 50 | 3 of 50 | 54, 55, 56 |
| owt2 | TS | nonemb | 40 of 50 | 14 of 50 | 2 of 50 | 60, 61, 62 |
| owt2 | BC | tied | 49 of 50 | 29 of 50 | 4 of 50 | 66, 67, 68 |
| owt2 | BC | e5_c | 45 of 50 | 17 of 50 | 1 of 50 | 72, 73, 74 |
| owt2 | BC | nonemb | 39 of 50 | 17 of 50 | 4 of 50 | 78, 79, 80 |

Under rho 0.5, power at +0.10 nats is 9 of 50 to 36 of 50, so a fast term of about 0.1 nats at width 96 would usually be missed on most grids. At +0.20 nats, power on rw at e5_c is 28 of 50 (TS) and 33 of 50 (BC). A non-detection at e5_c therefore rules out a large fast term (about 0.3 nats, the G3 size) under the control truth, not a 0.1 to 0.2 nat one. Size holds at rho 0.8: 1 to 4 false detections of 50 on every grid.

## Boundary controls at the real fitted E = 0 shape (addendum, 12-01-2026)

Pre-registered in the README addendum (commits 22d0331 and 5e28e22, both before any replicate ran; hashes in `results/prereg_hashes_before_controls_e0.txt`). Truth: each grid's own real M1 fit on the real losses (E 0, items 109 and 110), noise: the real fitted sigma_hat (9.276 on owt2, 11.108 on rw, items 109 and 110) times the per-point seed sd, rho 0 (the real width effect is 0 on TS). Grids: owt2 TS e5_c and rw TS e5_c. B = 200 width-RE draws per replicate, detect iff p <= 0.05. The replicates were cut from 100/50/50 to 40/20/20 per grid before running, on a timing test taken on the loaded host (skampere1, about 50 CPU seconds per replicate); on skampere2 the same code ran at about 14 CPU seconds per replicate, so the cut was larger than needed (160 replicates, 0.64 CPU hours, item 117).

| Dataset | Control | Planted (nats at width 96) | Detections | 95% Wilson | Rule | Items |
|---|---|---|---|---|---|---|
| owt2 | e0_null | 0.00 | 1 of 40 | 0.00 to 0.13 | detections <= 4 of 40, PASSED | 111 |
| owt2 | e0_fast03 | 0.30 | 18 of 20 | 0.70 to 0.97 | detections >= 16 of 20, PASSED | 112 |
| owt2 | e0_fast01 | 0.10 | 4 of 20 | 0.08 to 0.42 | descriptive | 113 |
| rw | e0_null | 0.00 | 1 of 40 | 0.00 to 0.13 | detections <= 4 of 40, PASSED | 114 |
| rw | e0_fast03 | 0.30 | 2 of 20 | 0.03 to 0.30 | detections >= 16 of 20, FAILED | 115 |
| rw | e0_fast01 | 0.10 | 0 of 20 | 0.00 to 0.16 | descriptive | 116 |

Reading under the pre-registered addendum rule:

1. **Size is acceptable on both grids at rho 0.** Under the real E = 0 truth the test falsely detects 1 of 40 on owt2 and 1 of 40 on rw (items 111 and 114; Wilson 0.00 to 0.13 each, so size is bounded below about 13%, not shown to be exactly 5%; the noise is independent, rho 0). In those null replicates the M1 fit itself lands on E = 0 in 0.525 (owt2) and 0.575 (rw) of replicates, so the boundary is a normal place for this fit to sit and the width-RE bootstrap handles it (items 111 and 114).
2. **owt2 TS e5_c: non-detection at a stated power.** Gates E1 and E3 pass (items 111 and 112). A planted fast term of +0.30 nats at width 96 is detected 18 of 20; of +0.10 only 4 of 20 (95% Wilson 0.08 to 0.42, item 113). The real fitted fast term on owt2 TS e5_c is 0.042 nats (item 100), below what this test detects reliably. So the p 0.236763 means: no fast term detected, with 18 of 20 power (Wilson 0.70 to 0.97) against +0.30 nats and 4 of 20 against about +0.10 or less. Two of the 20 planted +0.30 replicates were also missed (p 0.0995 and 0.1542), so +0.30 is made unlikely, not excluded.
3. **rw TS e5_c: underpowered.** E3 fails: +0.30 nats is detected only 2 of 20 (items 115; +0.10: 0 of 20, item 116), because the real noise scale there is 11.108 times the seed sd (item 110). The rw TS e5_c non-detection (p 0.567433, item 95) is underpowered at +0.30 nats (Wilson 0.03 to 0.30) and shows no fast-term evidence either way. (rw TS tied was not detected either, p 0.239760, so there was no detection to remove on rw.)
4. **What changes in the label.** The mechanical rule output stays CLEARED BY CORRELATION + E5 COUNT, because it rests on the 100-replicate gates run earlier. The substantive label becomes: owt2 TS e5_c non-detection at a stated power at the real boundary shape (power 18 of 20 at +0.30, 4 of 20 at +0.10, rho 0); rw TS e5_c is unresolved for lack of power. The bottom line is therefore still not "the fast term is removed": owt2 moves from detection under the tied count (p 0.021978) to non-detection under the E5 count (p 0.236763), with power only against effects well above the fitted 0.042 nats (item 100) to 0.194 nats (item 93).

Not covered here: the nonemb count (also E = 0, outside the rule), BC (E interior), a per-width slope effect (Next step 2), and other values of c (Next step 3). The noise is the real misfit-inflated scale, so power would be higher if the law were better specified.

## Design and checks

| Quantity | Value | Items |
|---|---|---|
| TS points per dataset, widths, training runs | 65, 16, 16 | 1, 3 |
| BC points per dataset, widths, training runs | 59, 16, 59 | 2, 4 |
| BC D / N_tied range | 5.052 to 77.732 | 2, 4 |
| Width-96 count: tied, e5_c, nonemb | 5.173e+06, 4.925e+05, 3.318e+05 | 1 |
| TS parity with folder 19 (k, width, N_tied, D, y exact) | rw True, owt2 True | 5, 6 |
| TS sd not bit-identical with folder 19 (rw), max relative difference | 5 rows, 2.22e-16 | 5 |
| Width-RE bootstrap unit tests (`test_clustered.py`) | 11 PASS, 0 FAIL | 7 |
| Library unit tests, `test_nested_lrt.py` (library unchanged) | 17 PASS, 0 FAIL | 8 |
| Control replicates run | 5400 of 5400 | 107 |
| CPU hours: gates, MDE, real data, total | 17.00, 8.46, 1.20, 26.66 | 108 |
| Wall minutes: gates, MDE, real data | 85.2, 42.4, 8.0 | 108 |

## Caveats

1. **Boundary fit under e5_c and nonemb (TS).** M1 puts E at its lower bound of 0 with alpha 0.0492 to 0.0556 (items 95, 96, 100, 101). On BC, E stays interior under every count (items 97 to 99, 102 to 104). The 12 gated controls simulate E = 2, alpha = 0.6; size and power at the real e5_c shape were measured afterwards in the boundary-controls addendum (12-01-2026, above): fine size, calibrated on owt2, underpowered on rw. An E = 0 floor is not a physical irreducible loss.
2. **The width random effect is a random intercept only.** It estimates 0 on all real TS ladders, so on real TS data it never changed the bootstrap. The 5 TS slices at a width come from one trajectory, so the correlation may live in the curve's shape along D (a per-width slope) rather than in an offset. A per-width slope effect, or resampling whole widths, is untested.
3. **The fitted width-96 fast-term size is descriptive.** Under the null the fitted M2 often relabels the slow term (folder 19, post hoc section). Here the null-control medians at width 96 run up to 0.157 nats (item 38) at a non-detecting median p of 0.5995 (1 of 50 false detections). The survive rule reads it only together with p <= 0.05.
4. **BC weights borrow the tuned recipe's seed sd.** BC was not seed-replicated, and its sigma_hat is about 20 to 27 times that sd (items 97 to 99, 102 to 104). The test is scale free in the weights; only the relative sd across widths matters.
5. **The c = 0.016594 count is an E5 phase 1 estimate on our own ladder** (primary M1, 30 points; its M1 95% set is 0.005 to 0.031 per `11_e5_embedding_ladder_runs/results.md`). It was applied to Porian unchanged. The verdict was not rerun at other c values inside that set.
6. **Compute overran the estimate.** The task estimated about 4.5 CPU-core-hours; the run used 26.66 CPU hours (item 108), because one replicate takes a median of 17.0 CPU seconds on this host (item 107) and 5400 replicates were planned. The worker count (12), replicate counts, B, seeds and rules were not changed to save time.
7. **Interpreter flag.** Scripts run with `python3 -P`, not `-I`, because numpy, scipy and pandas are in this host's user site directory, which `-I` hides. Every script except `check_results_md.py` imports `common` without putting its own folder on `sys.path`, so under `-P` they work only if the working directory is on the import path. On skampere1, the shell's `PYTHONPATH` ends in `:`, which adds the working directory. Without that, `python3 -P` raises `ModuleNotFoundError: No module named 'common'`. To rerun elsewhere, use `PYTHONPATH=. python3 -P ...` from this folder. README line 78 says that `-P` keeps the working directory off the path. That is true of `-P` itself but not of this host's environment; that line is inside the hashed preregistration text and is left unchanged. Porian was loaded only through `py_src.safe_pickle.load_xz_pickle`, with SHA-256 checked. Python 3.12.3 against the repository pin of 3.11 (item 107).
8. **Preregistration record.** The README, `controls.py` and `common.py` SHA-256s were written to `results/prereg_hashes_before_controls.txt` before the first control ran. Nothing is committed, so there is no commit-time proof. `summarize_controls.py` (file time 10:56:48) and `real_data.py` (10:57:15) were written 27 to 55 s after that hash file (10:56:20), while the gate controls were starting. Neither was modified afterwards, through the end of the gates and the real-data run. After the real-data run, only `report_numbers.py` (adding the M1/M2 coefficients to items) and reporting files were edited. No rule, seed, grid or control changed.
9. **Order of runs.** All 3600 blocking gate replicates (G1 to G3) finished before `real_data.py` ran: `results/logs/controls_gates.log` ends at 12:21:36, and `real_data.py` ran from about 12:21:47 to 12:29:47 (`results/real_results.json`). The 1800 non-blocking MDE replicates ran afterwards (`results/logs/controls_mde.log`, ending 13:12:10). They appended rows to `results/controls/*.csv`, and a second `summarize_controls.py` pass (13:12:21) overwrote `results/controls_summary.{csv,json}` and `results/logs/summarize.log`. That is why those files are newer than `results/real_results.json`. The MDE rows do not enter any gate or the decision rule.

## Next steps (graded)

1. **Done 12-01-2026:** control with each grid's real fitted M1 (including E = 0 for e5_c) as truth (addendum above, 0.64 CPU hours). Follow-up if wanted: more replicates on rw TS e5_c, where power is 2 of 20 at +0.30.
2. **High value:** a width-resampling or per-width-slope bootstrap on owt2 TS tied, to test whether folder 19's 9.512-times-seed-sd scatter is along-trajectory correlation that a random intercept misses.
3. **Medium:** rerun the e5_c test at c = 0.005 and c = 0.031 (the ends of E5's M1 interval) to see whether the e5_c non-detection depends on c within its uncertainty.
4. **Medium:** E5 phase 2 (Sherlock, not touched here) will give a c measured with larger bodies; rerun only the e5_c real stage then.

## Who ran this

Model Claude Opus 5.5 (`claude-opus-5-5`), harness Claude Code (Claude Agent SDK), reasoning effort setting not visible to the model, host skampere1.stanford.edu (12 workers, 1 BLAS thread each). This is not the pinned Claude Fable 5.1 max default. Numbers come from executed Python CPU fits. The addendum (boundary controls) was written and run 12-01-2026 by Claude Code with model Sonnet 5.5 (`claude-sonnet-5-5`), reasoning effort setting not visible to the model, on skampere2.stanford.edu (12 workers, 1 BLAS thread each, numpy 2.2.6, scipy 1.17.1, pandas 3.0.2); QA of the addendum: see the QA response (12-01-2026) section below, second paragraph.

## QA response (12-01-2026)

`QA_21.md` (Gemini 4 Carbon, PASS WITH FIXES) was applied without rerunning anything or changing any computed number or verdict. Changes: the alpha range (Finding 1), TS qualifiers on the zero width effect and on E = 0 (Findings 2 and 4), the item 38 wording (Finding 3), the substantive verdict next to the mechanical rule output and non-detection wording (Finding 6), Caveats 8 and 9 on run order (Finding 7), and the `-P` import note in Caveat 7 (Finding 8). Finding 5 is noted, not changed: those prose numbers (1.66%, c, 30 points, 0.005 to 0.031, 0.121756, 15 of 20, E = 2 and alpha = 0.6, 4.5 CPU-core-hours, the 0.005 standard error) come from cited files outside `results/` or are analytic, and the QA confirms they match their sources. Finding 8's code fix was not applied, because `controls.py` and `common.py` are hash-locked and the README rerun block is inside the hashed text. It is documented instead. No finding was judged wrong.

`QA_E0.md` (Gemini 4 Carbon at medium effort, Antigravity CLI, PASS WITH FIXES) reviewed the addendum after it was pushed to main (bf8edb2); the review came after that push, not before it, so these fixes are a follow-up commit. It reproduced all six rep 0 replicates on skampere1 (same detections, largest float difference 3.55e-06), confirmed the cut from 100/50/50 to 40/20/20 (5e28e22) came before the 160-replicate run (0a2c5bd) and that the folder checker exits 0. Applied: the wording is now no fast term detected at a stated power with Wilson intervals instead of excludes, calibrated, size is fine, says nothing and goes away (Finding 1); the superseded status and collaborator blurbs point to the addendum (Finding 5); the README result paragraph states the exact noise scales 9.276 and 11.108 (hashed line 86 says about 9.5 and stays untouched to keep the hash), and that skampere2 reran all 160 replicates from scratch, with rep 0 giving the same detections as the skampere1 timing test (Finding 2 and 3); the skampere2 host, worker count and package versions in item 117 were typed into report_numbers.py by hand, because no environment file was saved on skampere2 (Finding 4). No computed number or verdict changed, and nothing was rerun.

TLDR-end: [dark-matter: exp 21] All 12 grids pass 100-replicate gates. The mechanical rule output is CLEARED BY CORRELATION + E5 COUNT. Boundary controls at the real E = 0 shape (12-01-2026): owt2 TS e5_c non-detection (p 0.236763) comes with power 18 of 20 at +0.30 nats and 4 of 20 at +0.10; rw TS e5_c is underpowered (2 of 20 at +0.30), so the result stays unresolved overall, not removed.
