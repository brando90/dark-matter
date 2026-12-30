# Checkpoint: Experiment 40 paired `c` contrast (12-30-2026)

Created: 12-30-2026 16:08 CST
Last updated: 12-30-2026 16:26 CST

## Goal

Freeze and run the local zero-GPU derisking re-test of the two Experiment 39 failures.

## What ran

Pre-registration `40ce364` pushed. `run_exp40.py` completed. Control gates passed. `verify_exp40.py` 10/10. `pytest` 4/4.

## Results

`H40-1` NOT SUPPORTED. `H40-2` SUPPORTED. `H40-3` NOT SUPPORTED. `untied-50k` `c=1` `B=1999` `p=0.055`. Exact TOST `p=0.00439`.

## Stuck / blocked

nothing

## Next steps

1. Push Experiment 40 results and QA reconciliation to `origin/main`.
2. Agent-sync log and `[RUN DONE]` email.

## Brando to-do

none

## Log

- 12-30-2026 16:08 CST -- Wave 3 found `635813b` already on `origin/main`; started Experiment 40 pre-registration.
- 12-30-2026 16:09 CST -- Pre-registration pushed at `40ce364`.
- 12-30-2026 16:11 CST -- Analysis complete: H40-1 and H40-3 fail; H40-2 holds within experiment.
- 12-30-2026 16:20 CST -- stanford-claude quota-blocked; personal-codex Light QA FAIL 4 major / 6 minor; numbers reproduced.
- 12-30-2026 16:26 CST -- QA findings fixed and deterministically retested. No second review.
