# E5 results (2026-11-30)

**Dark matter is Rylan's one question: why do the tiniest models live off the scaling curve, and what correction brings them back?
E5 tests the embedding-accounting answer (N = N_nonemb + c N_emb) on a ladder we train.**

Status, 2026-11-30 16:50 PST: **phase 1 complete: 92 of 92 const rows (458 evals incl. cool legs and the bpe50k control). Interim c statement only, no dark-matter verdict (P3 needs phase 2).**
Harness and model: analysis code and run by ub9sc (Claude Code, claude-sonnet-5-5); training `train.py` on Sherlock L40S (pool job array 53727060, 20 tasks x 6 h: 85 rows; the 7 missing rows 111, 117, 134, 141, 158, 160, 165 finished in Slurm array 54186174, 3 h tasks, all 7 COMPLETED exit 0). Host of analysis: the agent's Linux machine (4 workers, 1,000 bootstrap refits).

## Phase 1 result on all 92 rows (`out/phase1/analysis.md`, 1,000 bootstrap refits)
- **Gate G1 passes (first):** untied-50k seed mean 4.732 at w128 (window [4.695, 4.795]) and 4.561 at w160 (window [4.501, 4.601]), 3 seeds each; against Porian's value on our easier validation slice (4.796 - 0.051 = 4.745 and 4.598 - 0.047 = 4.551) that is -0.013 and +0.010. (The `diff_to_porian_slice_adjusted` field in `out/phase1_85rows` and `out/phase1_interim_85rows` added the slice offset instead of subtracting it and reads -0.115/-0.084 there; the code is fixed, `out/phase1` is rerun, the G1 pass/fail verdict never depended on it.) w224/w288/w320 sit 0.03-0.035 below Porian (raw, offset about 0.05 expected). G2 (w480) needs phase 2.
- **c is near zero.** Primary (const leg, D/N=20, 30 seed-mean points, now 3 seeds in every cell): M2 c = 0.016, 95% set [0.007, 0.026] (one interval, P1 holds); M1 c = 0.017, set [0.005, 0.031]. Replication (cool@20, 30 points): M2 c = 0.015, M1 c = 0.017. Embedding parameters count about 1-2% of a body parameter in N under both models. The 7 added rows moved c by at most 0.001 from the 85-row read (0.015/0.016).
- **No second-term detection (P2 fails).** Wald z(B) = 1.38, dBIC (M1 minus M2) = 0.39 (replication -0.49). The bootstrap reads z = 12.33 and 95% [0.063, 0.086], disagreeing with Wald. M2's beta = 4.068 is alpha 0.068 + delta 4.0, the upper bound of `analyze.py`'s Nelder-Mead refinement of delta (0.005 < delta < 4.0); so the second term is pinned to a bound, which is my reading of why Wald and bootstrap disagree; I do not read the bootstrap z as a detection.
- **T0 (untied minus tied, nats, paired by seed, 3 pairs per cell):** about 0 at 8k vocab (-0.016 to -0.005, all intervals contain 0). 50k: +0.006 to +0.022. 32k: -0.004 to +0.012. Intervals that exclude 0: w160-50k (+0.012), w288-50k (+0.022), w320-32k (+0.012), w320-50k (+0.011).
- **Tokenizer control:** two pairs (w128 and w224 tied seed 0): own bpe50k minus neox -0.054 and -0.023; not fitted.
- **P3 (reverse ladder):** not run, needs phase 2 (the w384-and-up bodies, N_nonemb >= 17.6M; w384 has 17,694,720).

## What is verified (analysis code, before any real data)
Analysis code written by ub9sc (Claude Code, model claude-sonnet-5-5) on 2026-11-30; it runs the PREREG analysis (DM-4 addendum, Amendments 1-2).
Controls on synthetic ladders in `train.py`'s result.json format (30 points: 5 bodies x 3 vocab x tied/untied, 3 seeds, noise sd 0.006
per seed; true c = 0.4; `verify_out/verify.txt`, 100 bootstrap refits):
- Positive control (second term B = 3.0, beta 1.1): M2 c = 0.398, 95% set [0.399, 0.401] contains the true 0.4; Wald z(B) = 4.60, dBIC = 86.8, bootstrap z = 8.77: second term detected.
- Null control (B = 0): Wald z(B) = 0.08, dBIC = -4.57, bootstrap z = 1.60: P2 fails as it must; M1's c = 0.396, 95% set [0.39, 0.40] contains the true 0.4.
- Smoke: the 90 evals of the 18 exploratory A4000 runs in `../dm4_embedding_ladder/results_at1493_w224` (made after Amendment 2, chunk shuffle on; the other exploratory folders use a `run<idx>_result.json` layout that the loader skips) load; T0 and G1 run on them.
These are tests of the code on made-up numbers, not results about models.

## Phase 1 files
Raw result.json of the 92 finished rows: `raw/phase1/run<idx>/result.json` (MANIFEST.txt lists them, MISSING.txt is empty). Full tables: `out/phase1/analysis.md` and `analysis.json`. Earlier 85-row reads are kept in `out/phase1_85rows/` and `out/phase1_interim_85rows/`.

## Next
1. Phase 1 is done (92/92).
2. **Phase 2 is submitted (about 10:45 PST, 2026-11-30), pool array 54196074 running (tasks 0-2 on rows 206, 208, 202 since 15:56-16:04 PST, 3-9 pending at 16:12), no results yet.** Brando's Nov 25 yes ("do them, use stanford clusters if you need to GO", "do them all", no GPU-hour cap) covers it (hive mind's answer, 10:39). Sherlock jobs: fetch of 32 train shards 54196063 -> tokenize neox 54196065 and bpe8k 54196067 -> stats 54196070 -> pool array 54196074 (10 tasks x 2 d, one const row each with its cool@20 branch, resumable from ckpt.pt; scripts `../dm4_embedding_ladder/sherlock/phase2_prep.sh`, `phase2_pool.sbatch`). About 95 L40S-h (`../dm4_embedding_ladder/budget.md`). Then collect into `raw/phase2`, rerun with both `--runs` dirs; G2 (w480 within 0.05 of 3.771) first, then P3.
