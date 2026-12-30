# Experiment 40 results: paired `c` contrast and high-resolution re-test (12-30-2026)

**Doc link:** <https://github.com/brando90/dark-matter/blob/main/experiments/40_paired_c_contrast_and_highB_lrt_on_existing_ladders_start_30Dec2026/results.md>

**Status:** COMPLETE
**Last updated:** 12-30-2026 16:26 CST
**Pre-registration:** [`PREREG.md`](PREREG.md), committed at `40ce364` before any analysis script existed.
**Cost:** `$0.00`. Local CPU only. No new training.

## Phase table

| Phase | Status |
|---|---|
| Pre-registration freeze | DONE (`40ce364`) |
| Control gates G40-1 and G40-2 | DONE (both PASS) |
| `B=1,999` likelihood-ratio tests | DONE |
| Paired `c=1` versus `c=0` contrast | DONE |
| Exact sign-flip TOST | DONE |
| Manuscript / README / PDF updates | DONE (`VERIFY_PAPER_NUMBERS` 150/150; `verify_release.py` PASS; ICML 11 pages, body through page 8; mega report 41 pages) |

## Bottom line

On the already-collected Experiment 24 ladders, a pre-registered `B=1,999` re-test does **not** restore the `c=1` likelihood-ratio rejections to paper-wide significance, and the `untied-50k` `c=1` test no longer rejects at `0.05` (`p=0.055` versus the published `B=500` value `0.0459`). A paired contrast does support, at within-experiment Holm `0.05`, that `c=1` inflates the second-term statistic relative to a `c=0` one-term null (`p=0.0060` and `0.0255`). The exact sign-flip TOST on the 12 frozen fresh-token pairs is `p=0.00439`, which still misses `0.00125`. `H40-1` NOT SUPPORTED. `H40-2` SUPPORTED. `H40-3` NOT SUPPORTED.

## Control gates

| Gate | Requirement | Observed | Pass |
|---|---|---|---|
| G40-1 | `B=500`, seed `20261225` reproduces Experiment 24 `T` within `1e-6` and `p` within `1e-12` | all 4 ladders match exactly | yes |
| G40-2 | recomputed `t`-TOST matches `0.006003842239283741` within `1e-9` | `0.006003842239283741` | yes |

## High-resolution LRT (`B=1,999`)

| Arm | `c` | `T` | `p` (`B=1,999`) | Reject at `0.05`? | Clears `0.00125`? |
|---|---:|---:|---:|---|---|
| `untied_50k` | 0 | 0.0000 | 1.000 | no | no |
| `untied_50k` | 1 | 5.7766 | **0.055** | **no** | no |
| `tied_8k` | 0 | 0.0000 | 1.000 | no | no |
| `tied_8k` | 1 | 7.0797 | 0.017 | yes | no |

The published `B=500` values remain `p=0.0459` (`untied_50k`) and `p=0.0100` (`tied_8k`). The registered `B=1,999` re-test, which also uses new seeds, gives `p=0.055` on `untied_50k`.

## Paired contrast

Null: parametric bootstrap from the fitted one-term `c=0` law, `B=1,999`, same simulated losses at both counts. Statistic `Delta_T = T(c=1) - T(c=0)`.

| Arm | `T(c=0)` | `T(c=1)` | `Delta_T` | raw `p` | Holm `m=2` |
|---|---:|---:|---:|---:|---:|
| `untied_50k` | 0.0000 | 5.7766 | 5.7766 | 0.0060 | 0.0120 |
| `tied_8k` | 0.0000 | 7.0797 | 7.0797 | 0.0255 | 0.0255 |

`H40-2` SUPPORTED at the pre-registered within-experiment rule. Neither paired p-value clears `0.00125`.

## Exact fresh-token TOST

`n=12` frozen Experiment 36C-1 differences, margin `±0.030` nats, all `4,096` sign assignments.

| Quantity | Value |
|---|---|
| mean `C - B` | `-0.022058848440870433` nats |
| original `t`-TOST `p` | `0.006003842239283741` |
| exact lower one-sided `p` | `0.00439453125` (`18/4096`) |
| exact upper one-sided `p` | `0.000244140625` (`1/4096`) |
| exact TOST `p` | **`0.00439453125`** |
| clears `0.00125`? | no |

## Hypothesis verdicts

- **H40-1: NOT SUPPORTED.** Neither `c=1` `B=1,999` p-value is `< 0.00125`. The `untied_50k` arm also fails the ordinary `0.05` rejection. Both `c=0` arms remain non-rejecting.
- **H40-2: SUPPORTED.** Both paired-contrast p-values survive Holm `m=2` at `0.05`.
- **H40-3: NOT SUPPORTED.** Exact TOST `p=0.00439453125` is not `< 0.00125`.

Primary `m=5` Holm table (reporting only; H40-2 used the pre-registered two-arm family):

| Test | raw `p` | Holm `m=5` | reject `0.05` | clears `0.00125` |
|---|---:|---:|---|---|
| `untied_50k` `c=1` `B=1999` | 0.055 | 0.055 | no | no |
| `tied_8k` `c=1` `B=1999` | 0.017 | 0.051 | no | no |
| `untied_50k` paired | 0.006 | 0.024 | yes | no |
| `tied_8k` paired | 0.0255 | 0.051 | no | no |
| exact TOST | 0.00439 | 0.022 | yes | no |

## What this means for the paper

- The existing-ladder re-test does not restore the two Experiment 39 failures.
- The registered `untied-50k` `c=1` `B=1,999` re-test, with a new seed, is `p=0.055` and does not reject at `0.05`.
- The paired contrast is new within-experiment evidence that `c=1` inflates the second-term statistic; it is not paper-wide evidence.
- The GPU confirmation above `113.5M` body parameters remains the `#1` blocker.

## Checks

- `pytest test_exp40.py`: 5 passed
- `verify_exp40.py`: 22/22 PASS (full recomputation of gates, `B=1,999` LRTs, paired contrasts, Holm tables, and hypothesis verdicts)

## Reproduce

```bash
source "$HOME/uv_envs/dark-matter2/bin/activate"
cd experiments/40_paired_c_contrast_and_highB_lrt_on_existing_ladders_start_30Dec2026
python run_exp40.py && python verify_exp40.py && python -m pytest -q test_exp40.py
```

**TLDR-end:** [dark-matter: Exp 40 paired c contrast] Existing-ladder re-test does not restore the two Experiment 39 failures; paired contrast is within-experiment only; GPU confirmation remains the blocker.
