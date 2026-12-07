You are an independent reviewer (QA) of the research repository github.com/brando90/dark-matter, checked out at /lfs/skampere1/0/brando9/dm_qa_p2/repo (commit 275b838, main). The repository belongs to Brando Miranda; "ub9sc" is the assistant that asked you to review. Do the QA yourself, read-only: do NOT modify, commit or push anything in the repo, do not call any paid API or model, no network. Write only your report file.

Scope: experiments/11_e5_embedding_ladder_runs (raw/phase1, raw/phase2, out/phase2, out/phase1*, analyze.py, verify.py, results.md, README.md), experiments/dm4_embedding_ladder (PREREG with amendments, README, design.py, budget.md, sherlock/*.sbatch), and every statement about phase 2 in experiments/README.md, experiments/RESULTS.md and docs/.

Phase 2 headline numbers to RECOMPUTE from raw/phase2/*/result.json and raw/phase1/*/result.json (do not trust out/phase2/analysis.md; re-run or re-derive with python3, numpy/scipy, using analyze.py's own functions where sensible and also an independent re-implementation of the key fits):
1. c = 0.039 with 95% set [0.020, 0.060] on both phases (40 points); phase 1 alone c = 0.016; large-body-only (w384 and up) fit c = 0.160.
2. No second term: B = 0 (boundary solution), Wald z 0.00, dBIC = -7.38, bootstrap z 0.00 (earlier phase-1-only bootstrap z was 12.3).
3. P3 (reverse ladder): fit on w384 and up, mean residual of the small models = -0.082 nats, 5% of phase-1 points positive.
4. G2: our w480 untied-50k const-at-D/N=20 loss = 3.757 vs Porian's 3.771; G1 still passes.
5. 107.5 L40S GPU-hours for the 10 phase-2 rows (recompute from the wall-clock fields in result.json or Slurm records in the repo; say which field you summed and whether the GPU count is 1 per row), plus the 10 row values in results.md ("Phase 2 rows": const at D/N=20 and cool@20 for w384 to w704, untied-50k and tied-8k).
6. Verdict: PREREG says "undetermined" because P1 holds, P2 fails, and the P3 residual is outside the +-0.05 band. Re-read the PREREG decision rule (including amendments) and check that this is the verdict the rule gives on these numbers, and that P1, P2 and P3 are each evaluated as the rule defines them.

Also check: (a) every number and date in results.md and README.md of folder 11 against the raw outputs; (b) claims with no raw output ("unverifiable here", not "wrong"); (c) contradictions between results.md, README.md, experiments/README.md, RESULTS.md and the PREREG; (d) wording stronger than the numbers support (for example "no second term" from a boundary solution with one seed per cell; "the small models sit below the large-body law" as an interpretation; the claim that embedding parameters weigh about 4% of a body parameter); (e) stale statements (says "running"/"pending"/"interim"/"85 rows" for something that finished); (f) broken relative markdown links; (g) any secret in a tracked file; (h) the claim "analysis code unchanged" between the QA-fixed analyze.py and the one used for phase 2 (git log for the file).
Do not re-judge the science. Only check that what is written is what the data says.

Be exact: give file path and line for each finding, quote the claim and the recomputed value. Rank findings by severity (HIGH = a headline number or verdict is wrong; MEDIUM = contradiction or unsupported claim; LOW = stale text or broken link). Do not pad: if something is clean, say "clean: N claims recomputed, all match" with the count. For each finding give the exact suggested replacement text.

Write your report in Markdown to REPORT_PATH (a table of findings first, then a short list of the recomputed numbers with your value next to the written value, then counts: checked, matched, mismatched, unverifiable). Also print the same report at the end. At most 300 lines.

REPORT_PATH: /lfs/skampere1/0/brando9/dm_qa_p2/reports/p2.md
