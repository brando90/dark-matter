# Astra ultra QA of the E5 phase 2 numbers, 12-07-2026

Reviewer harness and model: Codex CLI, `gpt-6-astra`, reasoning effort ultra, Vals account (Brando's plan), run on skampere1 by ub9sc (Claude Code, claude-sonnet-5-5, orchestration), 2026-12-07 09:09 to 09:24 PST, against commit 275b838. Read-only review; the reviewer recomputed from `raw/phase1` and `raw/phase2` and made no repository change. Prompt: [prompt.md](prompt.md). Report as written: [p2.md](p2.md).

Result: 2 HIGH, 9 MEDIUM, 2 LOW findings; 64 claim groups, 51 matched. All 20 phase-2 loss values, c = 0.039, dBIC, P3 (-0.082, 1 of 20 positive), G2 (3.757 vs 3.771), the phase-1 numbers, T0, the gates and the "analysis code unchanged" claim reproduce. The mechanical verdict stays **undetermined**.

Re-check by ub9sc (Claude Code, claude-sonnet-5-5, 2026-12-07 10:30 PST):
- H1 confirmed: `analyze.py` sets RSS to infinity for any unconstrained solution with a negative coefficient, so B = 0 is not the minimiser of the non-negative objective. The reviewer's witness (E = 0.1181, 0, 0.0144; alpha 0.0745; c = 0.0385; B = 0.0395; beta = alpha + 4) has RSS 0.024037 against the reported 0.025006 (`check_witness_rss.py`). Fixed in results.md and the READMEs as wording and numbers; the bootstrap and profile need a rerun with a corrected solver (follow-up task, no training).
- H2 confirmed (the code's set is [0.01977, 0.06070]); M1 to M6, U1 to U3, L1 and L2 checked against the files and written into results.md, README.md and experiments/README.md. The 107.5 GPU-hours stays as the Slurm-accounting figure reported at collection; result.json gpu_seconds sums to 107.4.
- Not changed: PREREG.md (the reviewer's P3-subset and 17.7M points are disclosed in results.md instead), analyze.py, any raw file.

## Second review: the NNLS fix (2026-12-07, AT-3922)
- Reviewer: Codex CLI, model gpt-6-astra at ultra reasoning effort, Vals account, read-only; prompt `nnls_prompt.md`, report `nnls.md` (commit 6f910b6 under review). Orchestration, code and text fixes: Claude Code, claude-sonnet-5-5.
- Verdict of the report: the true NNLS is correct and its fit matches the reviewer's independent optimum (RSS 0.02403705); the legacy `--solver legacy` path reproduces the old numbers exactly.
- Findings fixed: M1 and M2 (bootstrap optimizer: extra starts, delta-bound start, and keep the lower RSS of the full and coarse fits; witness seeds now match), M3, M4, M5, L1, L2 (text in results.md and README.md), L3 (c tolerance 1e-7). The bootstrap fixes were checked by ub9sc against the reviewer's witness seeds, not re-reviewed by the QA. Final outputs: `../11_e5_embedding_ladder_runs/out/phase2_nnls` and `out/phase1_nnls` (1,000 refits per schedule).
