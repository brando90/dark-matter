# Experiment 40: paired `c` contrast and high-resolution re-test on existing ladders

**Doc link:** <https://github.com/brando90/dark-matter/blob/main/experiments/40_paired_c_contrast_and_highB_lrt_on_existing_ladders_start_30Dec2026/README.md>

**TLDR:** Pre-registered local re-test of the two Experiment 39 failures. The `B=1,999` likelihood-ratio tests and the exact fresh-token equivalence test do not clear `0.00125`; the paired `c=1` versus `c=0` contrast is supported only inside this experiment.

**Start:** 12-30-2026. **Status:** COMPLETE. **Pre-registration:** [`PREREG.md`](PREREG.md) at `40ce364`.

## Hypothesis

Separate `c=1` rejection and `c=0` non-rejection is not a paired contrast. `B=500` tests cannot attain `p < 0.00125`. The `n=12` fresh-token equivalence used a `t` approximation.

## Method

Reuse Experiment 24 `cool@20` single-arm ladders and the 12 frozen Experiment 36C-1 endpoints. Control gates first, then `B=1,999` likelihood-ratio tests, a parametric paired `Delta_T` test, and an exact `2^12` TOST.

## Result

`H40-1` NOT SUPPORTED (`untied-50k` `c=1` `p=0.055` at `B=1,999`). `H40-2` SUPPORTED (paired `p=0.0060` and `0.0255`, Holm `m=2`). `H40-3` NOT SUPPORTED (exact TOST `p=0.00439`). Full tables: [`results.md`](results.md).
