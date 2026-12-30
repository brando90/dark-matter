# Experiment 40: paired `c` contrast and high-resolution re-test on existing ladders

**Doc link:** <https://github.com/brandomiranda/dark-matter/blob/main/experiments/40_paired_c_contrast_and_highB_lrt_on_existing_ladders_start_30Dec2026/README.md>

**TLDR:** Local CPU re-test, frozen before computation, of the two Experiment 39 failures that a reviewer can still press: the separate `c=1` versus `c=0` likelihood-ratio decisions, and the `n=12` fresh-token equivalence.

**Start:** 12-30-2026. **Status:** PREREGISTERED, not yet run. **Pre-registration:** [`PREREG.md`](PREREG.md).

## Hypothesis

Experiment 24 reported that `c=1` rejects a one-term law and `c=0` does not, but it never tested the paired difference on the same ladders. Those tests used `B=500`, so they could not attain `p < 0.00125`. Experiment 36's fresh-token Two One-Sided Tests (TOST) used a `t` approximation on `n=12`. This experiment asks whether those claims survive a paired contrast, a `B=1,999` re-test, and an exact sign-flip TOST.

## Method

Reuse Experiment 24 `cool@20` single-arm ladders and the 12 frozen Experiment 36C-1 endpoints. Control gates first (parity with the published `B=500` tests and the published `t`-TOST). Then `B=1,999` likelihood-ratio tests, a parametric paired `Delta_T` test under the `c=0` one-term null, and an exact `2^12` TOST. Details: [`PREREG.md`](PREREG.md).

## Result

Not yet run. See [`results.md`](results.md).
