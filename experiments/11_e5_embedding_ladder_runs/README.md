# 11_e5_embedding_ladder_runs: E5, DM-4 embedding ladder runs on Stanford clusters (2026-11-25, updated 2026-12-07)

Question: does the embedding size at fixed body size move the small-model loss, and what weight c on embedding parameters puts the
tiniest models back on the curve (N = N_nonemb + c N_emb)? Design, PREREG (with Amendments 1 and 2) and the trainer are in
`../dm4_embedding_ladder/` and `../dm2_real_ladders/PREREG.md`; this folder holds the runs' raw results and the PREREG analysis.

State, 2026-12-07 (AT-3922): **phase 1 (92 rows) and phase 2 (10 rows) both collected** (`raw/phase1`, `raw/phase2`), analysed with the true-NNLS `analyze.py` in `out/phase2_nnls` (phase 1 alone: `out/phase1_nnls`; the earlier legacy outputs `out/phase2` and `out/phase1` are retained; `out/phase2_legacy_check` reproduces the combined-data legacy fits with `--solver legacy --nboot 0`, without rerunning their bootstrap). G1 and G2 pass; c = 0.0385, 95% set [0.021, 0.059]; B = 0.0395, Wald z 0.86, dBIC -5.80, bootstrap z 3.63, so P2 fails (needs all three > 2); P3 mean residual -0.082 (const) and -0.0487 (cool@20); PREREG verdict undetermined. See results.md and `../qa_astra_12-07-2026/`. Earlier 85-row reads: `out/phase1_85rows`, `out/phase1_interim_85rows`.

| phase | rows | host | job | state |
|---|---|---|---|---|
| 1 | 92 const rows of `runs.csv` (widths 128 to 320; 30 of them with three cooldown branches), about 68 L40S GPU-hours | Sherlock `gpu`, `-C GPU_SKU:L40S` | array 53727060 (20 pool tasks, 6 h each, `--requeue`; script `../dm4_embedding_ladder/sherlock/phase1_pool.sbatch`; rows claimed by `mkdir` in `$SCRATCH/dm4/phase1_claims`) | ended Mixed 2026-11-26 21:05 with 85 rows; the other 7 rows ran in array 54186174 (`sherlock_resubmit.sh`); 92 of 92 collected 2026-11-30 |
| 2 | 10 const rows (widths 384 to 704; each also ran cool@5, cool@10 and cool@20, 40 legs in all, the design planned cool@20 only), about 95 L40S GPU-hours planned | Sherlock | pool array 54196074 (after data prep 54196063/65/67/70; see results.md) | all 10 tasks COMPLETED exit 0 (107.4 L40S GPU-hours from result.json gpu_seconds; 107.5 reported from Slurm accounting); 10 of 10 rows collected 2026-12-07 |

## Files
- `analyze.py --runs <dir> [--runs <dir2>] --out <dir> [--nboot 1000]`: the PREREG analysis of whatever has landed (T0, M1/M2 with one pooled c per model and schedule
  profiled over a grid (no per-width c), P1, P2 with the bootstrap, P3 once phase 2 exists, gates G1/G2, tokenizer control, LR check).
  Choices where the PREREG leaves room: one intercept E_g per vocab (8k, 32k, 50k) for tied and untied alike; the bootstrap refits use
  a coarser (alpha, delta) grid and a 0.05 c grid; P3 predicts only vocab groups that have a large-body ladder (not 32k); Porian's
  tuned-short-const points are pooled in P3 only through `--porian-csv` (on by default when `curves.csv` exists; counted as untied, N_emb = 2 V w, Amendment 1). The code does not test G1/G2 or the agreement of the const and cool@20 schedules: read the Gates section and the replication fit before using a P3 verdict (the PREREG makes it undetermined if a gate fails or the schedules disagree).
- `make_fake_runs.py`, `verify.py`: synthetic ladder with known c and a known second term, positive and null control (outputs in `verify_out/`).
- `collect.sh`: packs the small `result.json` of complete rows into `raw/phase<k>/run<idx>/` and lists the missing rows.
- `sherlock_resubmit.sh`: frees stale claims and resubmits the phase-1 pool on Sherlock.
- `results.md`: results, with harness and model named for every part.

Collected results go to `raw/phase<k>/run<idx>/result.json` (small files only, no checkpoints).
