# 11_e5_embedding_ladder_runs: E5, DM-4 embedding ladder runs on Stanford clusters (2026-11-25, updated 2026-11-30)

Question: does the embedding size at fixed body size move the small-model loss, and what weight c on embedding parameters puts the
tiniest models back on the curve (N = N_nonemb + c N_emb)? Design, PREREG (with Amendments 1 and 2) and the trainer are in
`../dm4_embedding_ladder/` and `../dm2_real_ladders/PREREG.md`; this folder holds the runs' raw results and the PREREG analysis.

State, 2026-11-30 08:00 PST: **no phase-1 run has been collected yet.** Sherlock array 53727060 (20 pool tasks) ended Mixed on
2026-11-26 21:05 (some tasks killed by signal 9); its rows sit in `$SCRATCH/dm4/phase1` on Sherlock and are collected with
`collect.sh` once a Duo-approved Sherlock connection is open (Brando's phone: Duo push, asked once at 07:46, not approved).

| phase | rows | host | job | state |
|---|---|---|---|---|
| 1 | 92 const rows of `runs.csv` (widths 128 to 320; each with its cooldown branches), about 68 L40S GPU-hours | Sherlock `gpu`, `-C GPU_SKU:L40S` | array 53727060 (20 pool tasks, 6 h each, `--requeue`; script `../dm4_embedding_ladder/sherlock/phase1_pool.sbatch`; rows claimed by `mkdir` in `$SCRATCH/dm4/phase1_claims`) | ended Mixed 2026-11-26 21:05; rows not yet counted; resubmit of the unfinished rows with `sherlock_resubmit.sh` |
| 2 | 20 rows (widths 384 to 704), about 95 L40S GPU-hours | Sherlock | not submitted: after phase 1 shows the gates hold (PREREG) | waiting |

## Files
- `analyze.py --runs <dir> [--runs <dir2>] --out <dir> [--nboot 1000]`: the PREREG analysis of whatever has landed (c per width via the
  profile of c, T0, M1/M2 with c profiled, P1, P2 with the bootstrap, P3 once phase 2 exists, gates G1/G2, tokenizer control, LR check).
  Choices where the PREREG leaves room: one intercept E_g per vocab (8k, 32k, 50k) for tied and untied alike; the bootstrap refits use
  a coarser (alpha, delta) grid and a 0.05 c grid; P3 predicts only vocab groups that have a large-body ladder (not 32k); Porian's
  tuned-short-const points are pooled in P3 only through `--porian-csv` and only after G1 passes on all five phase-1 bodies.
- `make_fake_runs.py`, `verify.py`: synthetic ladder with known c and a known second term, positive and null control (outputs in `verify_out/`).
- `collect.sh`: packs the small `result.json` of complete rows into `raw/phase<k>/run<idx>/` and lists the missing rows.
- `sherlock_resubmit.sh`: frees stale claims and resubmits the phase-1 pool on Sherlock.
- `results.md`: results, with harness and model named for every part.

Collected results go to `raw/phase<k>/run<idx>/result.json` (small files only, no checkpoints).
