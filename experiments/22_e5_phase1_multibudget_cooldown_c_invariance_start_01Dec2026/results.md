# Experiment 22 results (12-01-2026): E5 phase 1 across budgets and cooldowns: c is near zero but per-width fits of the one-term law drift with width, and the annealed joint surface is not clean

As of 12-01-2026, 19:25 UTC.

**Status sentence:** On the 92 finished E5 phase-1 runs, the embedding weight c is near zero on 6 of 7 slices (95% sets inside [-0.0232, +0.0315]), but per-width fits of M1 push it from +0.011 at w128 to -0.076 at w320 on const@20 (p 0.0160; M1 residuals are about 6 times the seed noise, so c_w may absorb body curvature) and the 90-point annealed joint surface rejects the single-N-slope law (p 0.0040), so the pre-registered rule gives **FAIL** on checks 1, 2 and 4; check 3 passes (no per-budget drift detected on the annealed slices, dBIC -2.27, p 0.0758).

**Collaborator message:** E5 phase 1 re-analysed across all four constant-LR budgets and all three cooldowns (exp 22). Embeddings count roughly -2% to +3% of a body parameter wherever the one-term law fits (95% sets; point estimates -1.2% to +1.7%). Per-width fits do not give a constant weight: they make it fall from about +0.01 at the smallest bodies to about -0.08 at w320, though the one-term law misfits well above seed noise, so that drift may be body curvature rather than a change in the embedding weight; the annealed (N, D) surface wants extra small-end structure. The fitted "fast term" is a degenerate reshuffle (gamma at its bound, intercepts collapse), not a clean +0.15 nat term. All controls passed first. Numbers: `results/report_numbers.txt`.

**Verdict: FAIL (check 1: FAIL, 2: FAIL, 4: FAIL)**

Who and how: Claude Code (harness), model `claude-opus-5-5` (Opus 5.5), default effort, host skampere1.stanford.edu. Every number below comes from executed Python CPU fits (`controls.py`, `real.py`, `verify_estimators.py`), printed by `report_numbers.py`; none is a model reading of the files. `check_results_md.py` checks every table number against the cited item.

## Inputs, reproduction gate, cost
| what | value | items |
|---|---|---|
| inputs | 92 result.json files read-only, manifest SHA-256 383fc89025fbe4e5e7486b6a2ee6b3cd752ac6dabf7bfb66834d8e39bb0fb407 | 1 |
| reproduction of folder 11 const@20 M1 on [0, 3] | c 0.016593743571, RSS 0.009533180502, largest absolute difference 0.0e+00 (pass at 1e-9 True) | 2 |
| cost | 2.30 CPU core-hours (controls 2.24, 22.9 min wall; real tests 0.05 worker CPU, 1.4 min wall), 6 workers | 53 |

The request estimated about 0.8 CPU core-hours. The measured cost is 2.30 on Python 3.12.3, NumPy 2.2.6, SciPy 1.17.1 (item 53). The total also includes parent-process CPU (0.40 s for the controls, 25.39 s for the real tests, `results/run_environment.json`), which is why 2.24 + 0.05 is below 2.30; `verify_estimators.py` is not included. Almost all of the cost is in the 400 control likelihood-ratio tests (LRTs) of 300 draws each.

## Controls (run and read before any real test; 40 datasets per condition, B = 300, reject = p <= 0.05)
| test | null rejections (gate <= 6) | planted detections (gate >= 32) | control | items |
|---|---|---|---|---|
| per-width c, const@20 design | 3 of 40 | 40 of 40 (width drift) | PASSED | 3 |
| per-width c, cool@20 design | 1 of 40 | 40 of 40 (width drift) | PASSED | 4 |
| per-budget c, cool@{5,10,20} | 2 of 40 | 40 of 40 (budget drift) | PASSED | 5 |
| per-budget c, const@{2.5,5,10,20} | 2 of 40 | 40 of 40 (budget drift) | PASSED | 6 |
| joint fast N term, 90 cool points, c fixed | 0 of 40 | 40 of 40 (+0.15 nat at w128) | PASSED | 7 |

No test is UNRESOLVED. The controls use per-seed noise sd 0.006. The real fits leave much larger residuals: residual sd 0.01993 (const@20 width test) and 0.03769 (joint test). The planted-term power therefore applies to the control noise level, not to the real one (see Caveats).

## Check 1: M1 c profile per slice (30 points each)
| slice | c | 95% set | alpha | RSS | pass | items |
|---|---|---|---|---|---|---|
| const@2.5 | +0.0604 | [+0.0146, +0.1232] | 0.0869 | 0.15505 | False (set leaves [-0.07, 0.10]) | 9 |
| const@5 | +0.0025 | [-0.0130, +0.0198] | 0.3156 | 0.04715 | True | 10 |
| const@10 | +0.0013 | [-0.0114, +0.0153] | 0.2032 | 0.01550 | True | 11 |
| const@20 | +0.0166 | [+0.0039, +0.0306] | 0.1629 | 0.00953 | True | 12 |
| cool@5 | -0.0011 | [-0.0131, +0.0122] | 0.3240 | 0.03153 | True | 13 |
| cool@10 | -0.0118 | [-0.0232, +0.0007] | 0.2042 | 0.01600 | True | 14 |
| cool@20 | +0.0173 | [+0.0045, +0.0315] | 0.1695 | 0.00959 | True | 15 |

Every set excludes 0.5 and 1.0. const@2.5 fails only on the upper edge (+0.1232 > 0.10). Its M1 fit is degenerate: E_32k sits at 0.0000 and alpha is 0.0869 with RSS 0.15505, 16 times the const@20 RSS (item 9). At 2.5 tokens per parameter the one-term law does not describe the slice, so that c is not a clean estimate.

## Check 2: per-width c_w vs shared c (30 points, k 10 vs 6, B = 500)
| slice | T | p | dBIC | c_w at w128, w160, w224, w288, w320 | shared c | result | items |
|---|---|---|---|---|---|---|---|
| const@20 | 19.031 | 0.0160 | +5.43 | +0.0110, +0.0107, -0.0211, -0.0466, -0.0765 | +0.0166 | FAIL | 16 |
| cool@20 | 13.824 | 0.0359 | +0.22 | +0.0112, +0.0169, -0.0116, -0.0362, -0.0570 | +0.0173 | FAIL | 17 |

The drift has a similar shape on both schedules: c_w overall falls with width and turns negative from w224 up (cool@20 first ticks up from +0.0112 at w128 to +0.0169 at w160; const@20 is +0.0110 then +0.0107). Because M1 is misspecified (Caveats), this is a drift of the per-width fits, not yet a measured change in the embedding weight. It is opposite to the planted control drift, which was largest at w128.

## Check 3: per-budget c_r vs shared c (B = 500)
| design | dBIC | T | p | c_r | shared c | result | items |
|---|---|---|---|---|---|---|---|
| cool@{5,10,20} (90 points, k 18 vs 16) | -2.27 | 6.726 | 0.0758 | -0.0011, -0.0118, +0.0173 | -0.0007 | PASS | 18 |
| const@{2.5,5,10,20} (120 points, k 24 vs 21), descriptive | -1.44 | 12.923 | 0.0120 | +0.0603, +0.0025, +0.0013, +0.0166 | +0.0179 | descriptive | 19 |

The const LRT treats the four budgets as independent. They are points on the same trajectories, so its p is optimistic. Its signal comes from const@2.5 (+0.0603).

## Check 4: joint M1_joint vs M2_joint on the 90 annealed points (B = 500)
| c | T | p | dBIC | M2 gamma | M2 alpha | fitted fast term at w128 / w320 | result | items |
|---|---|---|---|---|---|---|---|---|
| fixed at 0.016594 (primary) | 7.281 | 0.0040 | -1.72 | 4.1884 | 0.0384 | 0.0585 / 0.0000 | FAIL | 20 |
| re-profiled (secondary) | 7.355 | 0.0020 | -1.64 | 4.1877 | 0.0377 | 0.0606 / 0.0000 | (agrees) | 21 |

The bootstrap LRT rejects, but BIC prefers M1 (dBIC -1.72). The M2 optimum is degenerate. gamma sits at its upper bound (alpha + 0.15 + 4). The slow term flattens into an intercept (alpha 0.0384, A 3.9565), and the vocabulary intercepts collapse to 0.1057, 0.0025 and 0.0000 (item 20). This is the same bound-pinned pattern folder 11 saw at D/N = 20. My reading, not tested here: the rejection says the one-slope joint law misfits the annealed surface (residual sd 0.03769, about 6 times the seed noise). It does not establish a 0.15-nat fast N term.

## Descriptive: T0 (untied minus tied, nats) and tying-only c_tie
T0 with 3 seed pairs (const) or seed 0 only (cool). Full tables are in `results/t0_all_slices.csv` and items 22 to 42.
| slice | 50k: w128, w160, w224, w288, w320 | items |
|---|---|---|
| const@2.5 | -0.0125, -0.0167, -0.0053, +0.0781, +0.0709 | 24 |
| const@5 | +0.0154, +0.1230, +0.0542, +0.0356, +0.0366 | 27 |
| const@10 | +0.0606, +0.0395, +0.0270, +0.0358, +0.0248 | 30 |
| const@20 | +0.0061, +0.0116, +0.0116, +0.0220, +0.0108 | 33 |
| cool@5 | +0.0030, +0.1394, +0.0121, +0.0417, +0.0267 | 36 |
| cool@10 | +0.1076, +0.0396, +0.0109, +0.0375, +0.0229 | 39 |
| cool@20 | +0.0101, +0.0029, -0.0033, +0.0196, +0.0099 | 42 |

At 50k, untying makes the loss worse in 31 of 35 entries, on every schedule and budget.

c_tie is the tying-only weight, normalized by the tied ladder's local slope dL/dN_nonemb. It is free of the cross-vocabulary E_g trade-off.
| slice | 8k | 32k | 50k | items |
|---|---|---|---|---|
| const@2.5 | -0.0371 [-0.2843, +0.2100] | -0.0020 [-0.0157, +0.0118] | -0.0012 [-0.0228, +0.0204] | 43 |
| const@5 | -0.1235 [-0.5366, +0.2897] | -0.0150 [-0.0384, +0.0084] | -0.0223 [-0.0462, +0.0016] | 44 |
| const@10 | -0.0246 [-0.1270, +0.0779] | -0.0042 [-0.0649, +0.0566] | -0.0278 [-0.0487, -0.0070] | 45 |
| const@20 | +0.0297 [-0.0165, +0.0759] | -0.0024 [-0.0199, +0.0151] | -0.0071 [-0.0188, +0.0047] | 46 |
| cool@5 | -0.0063 | -0.0166 | -0.0190 | 47 |
| cool@10 | -0.0015 | -0.0222 | -0.0385 | 48 |
| cool@20 | +0.0360 | +0.0050 | -0.0048 | 49 |

The tying-only weight of the second embedding matrix is at or below zero at 50k on all 7 slices and at 32k on 6 of 7 slices (cool@20 is +0.0050). The 50k interval at const@10 excludes zero (-0.0278, interval [-0.0487, -0.0070]). This agrees with T0 but only partly contradicts the positive c (+0.0166) that the cross-vocabulary fit gives at const@20 and cool@20: at const@20 the 50k interval [-0.0188, +0.0047] lies below +0.0166, while the 32k interval [-0.0199, +0.0151] overlaps zero and nearly reaches +0.0166, and cool@20 has one seed and no interval. Estimator check (item 50): on near-noiseless synthetic data, true 0.016 is recovered as +0.0146 to +0.0159, and true 0.1 as +0.0661 to +0.0925 (biased toward 0 when c is large).

## Caveats
- The tests assume independent Gaussian noise around the fitted law. The real residual sd (0.01993 on const@20, item 16) is about 6 times the seed-mean noise (0.006 / sqrt 3). So M1 is misspecified, and the per-width c_w and the M2 term can absorb structured misfit as well as a true change in c. A rejection says the fixed-c one-term (or joint) law is inadequate; it does not by itself say why.
- The controls show calibration and power at noise sd 0.006, not at the real residual level.
- The cool budget control was gated on p <= 0.05, not on check 3's dBIC <= 0 rule; under dBIC > 0 it gives 0 of 40 null and 40 of 40 planted (item 5), so it passes under both rules.
- cool slices are single-seed. const slices at different budgets share trajectories (checks 1 and 3 const are not independent across tpp).
- The local 0.0005 grid around the refined minimum in check 1 was added after a synthetic test, before any real fit. The budget-drift values at tpp 5 and 10 are interpolated linearly in log2 tpp, because the request gave only the endpoints.
- Phase 2 (w384 and up) is still running on Sherlock and was not touched. Folders 11 and dm4 were read only; nothing was written there.

## Next steps (graded)
1. **(high value, cheap CPU)** Refit check 2 with a law that leaves seed-level residuals (for example per-width E offsets or the joint law per width) to see whether the c_w drift survives once the M1 misfit is absorbed. Plan it as a new numbered folder before running it.
2. **(high value, needs phase 2)** When phase 2 lands, test whether the negative c_w trend continues at w384 to w704. Only those widths separate a real width-dependent embedding weight from small-body curvature.
3. **(medium)** Rerun the check-4 controls at the real residual sd (0.0377) to see whether a 0.15-nat fast term is detectable at that noise level at all.
4. **(low)** Google Doc, LaTeX file and email of this result per the shared rules. Not done here, because the request said a separate QA pass commits.

## QA response (12-01-2026)
As of 12-01-2026. QA_22.md (Antigravity, Gemini 4 Carbon) findings 1 to 5 and the RESULTS.md date in finding 7 are applied above and in the index files; no number or verdict changed. Finding 6 needs no fix: this folder never names `results/run_log.txt`, and README.md documents the run logs in `logs/`, which the QA used to confirm that the controls ran first. The rest of finding 7 needs no fix in the results: it describes the checker's scope and the untracked HELPER_PROMPT.md, which is not part of this folder. `check_results_md.py` now also checks the prose w320 value and the 32k/50k c_tie counts that findings 1 and 2 caught.

**TLDR-end:** [dark-matter: exp 22] Pre-registered FAIL on checks 1, 2 and 4 of 4: c is near zero on 6 of 7 E5 phase-1 slices, but per-width M1 fits drift with body width (+0.011 at w128 to -0.076 at w320, p 0.0160, possibly body curvature since M1 residuals are about 6 times seed noise), and the annealed joint surface rejects the one-slope law through a degenerate bound-pinned fast term (p 0.0040), with all controls passed first; produced by Claude Code running `claude-opus-5-5`.
