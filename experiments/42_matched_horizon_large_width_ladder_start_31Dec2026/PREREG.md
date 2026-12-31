# Experiment 42 preregistration • Matched training horizon • 12-31-2026

**As of 12-31-2026. WIP for full-scale execution.** Source snapshot `0de5e8b71ae1f69143a69b2db2abb4f97e1c53b5`.
This design extends [Experiment 41](../41_large_width_count_and_fresh_tokens_start_30Dec2026/PREREG.md). It asks whether
embedding counts worsen large-width predictions and amplify the apparent fast scaling term when all widths train
at the same token-to-body-parameter ratio and update count. At large widths it also asks whether fresh and
repeated continuations stay within the previously registered loss margin. This wave fixes the design and tests
its offline prerequisites on synthetic fixtures.

## Schedule and data

- Keep the untied dense Transformer, vocabulary of 8,192 byte-pair tokens, loss normalization, AdamW settings,
  peak learning-rate rule, 40-step warmup, 80-step cooldown and validation targets from Experiment 41. Body
  count `N0 = 13 d w²`, full count `N1 = N0 + 2 × 8192 × w`, width `w = 64d`. Both counts exclude
  normalization weights. Use four fresh initialization seeds per width, `420000 + 100d + s` for `s = 0…3`.
- Set each logical batch to exactly `d³` sequences of 128 next-token targets. Run 4,992 optimizer updates to
  exactly `12 × N0` targets, then 9,984 further updates to exactly `36 × N0` seen targets. All widths and
  branches share these step boundaries. One logical batch is one optimizer update, with sample-weighted
  microbatch accumulation if needed. Apply the absolute step schedule
  `peak × min(1, j/40, (14977−j)/80)` from step 1 through 14,976. Use a registered microbatch configuration
  with identical grouping for the two branches of a start. The logical batch differs from Experiment 41.
  The absolute warmup and cooldown are held fixed from Experiment 41, so their fractions of the training
  horizon change.
- Each training record occupies 129 physically disjoint uint16 positions inside one shard. The first 128 are
  input and the last 128 are their shifted targets. Drop incomplete tails at shard boundaries. Fix the
  ascending shard manifest before planning streams. Assign globally disjoint ranks to all 40 families in
  ascending width, then start order. Map ranks to shard records by one seeded affine bijection of the whole
  eligible pool, with seed 420001 and stride coprime to pool capacity. This prevents position reuse anywhere
  in the fresh ladder. The deterministic affine ordering can preserve regularities in token spacing.
  Distinct positions can still contain repeated document text.
- All 40 starts continue fresh with `24 × N0` unused targets. Widths 896, 960, 1024 and 1088 also continue
  from the exact same step-4,992 model, AdamW moments/counters and random number generator state. The repeat
  continuation processes the trunk records twice, once per seeded affine ordering (seed
  `initialization_seed + 2000000 + cycle`, cycles 0 and 1). It sees exactly `36 × N0` total targets but only
  `12 × N0` distinct target positions. Apply the same learning rates, batch sizes, update counts and
  validation to both continuations. Record checkpoint state fingerprints, step and token counters at both
  restores before consuming continuation data. Retain the 40 trunk checkpoint receipts, 56 final endpoints
  and 16 fresh/repeat pairs for a complete run.
- Use RefinedWeb with DM4's original bpe8k tokenizer, frozen validation file and reference-nat conversion.
  Keep train shards disjoint from validation shard 0 and tokenizer-training shards 1–3. Pin a revision, the
  tokenizer artifact and every tokenized shard before eligibility review. The eligibility gate requires origin
  and tokenizer lineage from authorized evidence, sufficient verified capacity for all 40 disjoint streams,
  a validated checkpoint/stream integration on the execution environment, and verified resources for the
  whole design. Before the sweep, keep Experiment 41's actual parameter count, shifted-label, split,
  permutation disjointness, uniform-logit, finite initial loss and falling fixed-batch loss checks.
  No substituted rows, duplicate windows, reduced ladder, shortened schedule or second eligibility route.

## Forecast lock and decisions

For the descriptive out-of-sample comparison, fit only terminal fresh losses at widths **256, 320, 384, 448,
576, 704**. Use exactly four starts per width and equal-weight width means. Fit `E + A (N/10⁶)^(−p)` using
the same nonnegative least-squares one-term grid/refinement as Experiment 41, separately for `N0` and
`N1`. Before releasing target losses, save both sets of predictions for widths **896, 960, 1024, 1088**, with
fit-input and fitter digests. No target losses may inform fitting, tuning or eligibility. After receipt lock,
score signed error (prediction minus mean of exactly four terminal fresh losses), absolute error at each
target, root mean square error over the four targets and the full/body root mean square error ratio if
defined. A predictive win requires strictly smaller body-only absolute error at every target. Report
invalid fits as unresolved and withhold the affected forecast.

Carry forward the two Experiment 41 primary analyses for these new step-14,976 endpoints: the paired
count-statistic bootstrap on ten four-start fresh width means (3,999 ladders, the same additive
Gaussian null and body-only control), and the paired freshness equivalence test on the 16 large-width
pairs (margin ±0.030 reference nats, exact 65,536 sign assignments and all four width means strictly
within the margin). Use the analysis constants, seeds, reporting and tie rules of the original plan.
The ten-width count test runs only after the forecast is locked. Keep the positive count contrast,
body-only control `p ≥ 0.05`, Holm correction across exactly two tests at 0.05, and raw `p < 0.00125`
for each supported claim. Leave the Experiment 39 historical family intact. Joint confirmation
requires both supported primary tests; readiness additionally requires the four-target predictive win.
Missing data or failed prerequisites leave the affected decisions unresolved. Equal duration across widths
here means equal optimizer updates and equal tokens per body parameter. Wall time and compute vary by
width. Differences from Experiment 41 could also reflect the changes in batch size and schedule fractions.
