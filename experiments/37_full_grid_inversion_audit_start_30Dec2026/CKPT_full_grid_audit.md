# Full-grid inversion audit checkpoint — 12-30-2026

Created: 12-30-2026 12:23 CST
Last updated: 12-30-2026 12:26 CST

## Goal
Test numerical binary-search inversion against the entire prespecified margin grid on three existing surfaces.

## What ran
Plan 88e97f1 was pushed before execution. Completed all 153 margin evaluations locally with two workers; saved all inputs, source hashes, and outputs.

## Results
153/153 evaluations; 3/3 cases have monotone decisions, no accepted margin above the binary return. Thresholds: 0.06 (rw), 0.07 (owt2), 0.40 (own joint means). This does not validate 95% coverage.

## Stuck / blocked
Nothing. Local CPU, 2 workers, no GPU, $0.00. Codex is the sole writer and notifier. In-process supervision; resume script skips recorded margins and checks input hashes.

## Next steps
[p 9/10] Finish deterministic artifact verification, the single Stanford Claude Light QA pass, report integration, and publication.

## Brando to-do
None.

## Log
12-30-2026 12:23 CST -- Frozen 3-case, 153-margin audit prepared before execution.

12-30-2026 12:26 CST -- All 153 evaluations completed; numerical gate PASS on 3/3 cases, with statistical coverage explicitly unvalidated.
