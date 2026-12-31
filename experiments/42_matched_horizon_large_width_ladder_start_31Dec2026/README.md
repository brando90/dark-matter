# Experiment 42 • Matched training horizon at ten widths • 12-31-2026

**As of 12-31-2026. WIP for full-scale execution.** Wave 5 delivers the
[preregistration](PREREG.md), [ten-width resource inventory](inventory.csv), an offline corpus preflight and
the locked forecasting entry point. It produces no new training outcomes or scaling verdict.

## Scientific evidence

[Experiment 41](../41_large_width_count_and_fresh_tokens_start_30Dec2026/results.md) ran 40 starts for 480
steps, at 0.0160–0.0185 seen targets per body parameter. Its body-only forecasts had lower absolute error on
all four held-out widths. The counting test missed its raw threshold (p = 0.009) and failed the body-only
control (p = 0.027). Fresh-versus-repeat equivalence passed for that schedule. Those outcomes leave the
matched-duration claims unresolved. Experiment 42 fixes the 12-to-36 schedule and the six-width forecast
fit before collecting any new losses.

## Resource inventory

At each width the trunk uses 4,992 updates and the final fresh trajectory uses 14,976 updates. At the largest
width a start consumes **3,139,289,088** fresh next-token targets before branching and **9,417,867,264**
in total on the fresh path. Across the 40 starts the fresh path uses **137,528,082,432** targets. The 16
repeat continuations raise the training total to **214,859,513,856** targets and **758,784** optimizer updates.

- `min_u16_bytes_all_starts` counts distinct packed records for all four starts at each width. The full
  design needs **1,074,438,144** complete 129-token records, or at least **277,205,041,152 bytes** of uint16
  training data. Shard tails, unused eligible records, validation, source data and metadata increase
  actual storage. This figure describes a future input, with no corpus stored here.
- `checkpoint_payload_bytes_one` counts one float32 model plus two float32 AdamW moment arrays, including
  trainable root mean square normalization weights. Retaining one shared snapshot for all 40 starts
  requires **51,085,455,360 bytes** of tensor payload. This excludes serialization, counters, random number
  generator state, gradients, activations, live copies and additional snapshots. It is a disk-payload
  estimate, so a measured device memory check is still required.
- `body_6nd_flops_all_starts` is the conventional `6 × N0 × seen targets` compute proxy. It sums to
  **2.504 × 10²⁰** floating-point operations. `matmul_flops_all_starts` includes the output projection and
  ideal causal attention and sums to **2.631 × 10²⁰**. The latter uses
  `6 × (N0 + 8192w + 129dw)` per target. Both exclude validation and hardware-dependent overhead.
  The largest logical batch has 4,913 × 128 targets and requires a validated microbatch plan.
  Neither estimate establishes throughput, elapsed time or device eligibility.

## Corpus gate

The 12-30-2026 [Experiment 41 design receipt](../41_large_width_count_and_fresh_tokens_start_30Dec2026/design41.py)
pins one training shard of **126,698,974** tokens. It would provide 982,162 complete records at the new
stride. The [frozen DM4 Phase 0 summary](../dm4_embedding_ladder/data_phase0/bpt.json) lists 983,083,281
training tokens for eight shards. Even pooling every shard tail gives at most 7,620,800 complete records,
a shortfall of at least **1,066,817,344** records. The Phase 0 summary supports this capacity bound.
The committed Phase 0 `bpt.json` file has a different digest from the Experiment 41 runtime
`bpt.json` used for loss normalization. Experiment 41's [design receipt](../41_large_width_count_and_fresh_tokens_start_30Dec2026/design41.py)
and [sanity receipt](../41_large_width_count_and_fresh_tokens_start_30Dec2026/raw/sanity_0.json)
pin the same runtime digest. The preflight uses that runtime digest for validation.
Live corpus size, its revision and tokenizer lineage, throughput, and full trainer integration have no
verification in this assignment.

`preflight42.py` checks capacity before reading token files. It verifies length, hash, token ID range,
excluded shard roles and duplicate shard content, then emits a compact assignment for all 40 starts.
The manifest is JSON with `corpus` set to `tiiuae/falcon-refinedweb`, a 40-character `revision`, a
64-character `tokenizer_sha256` and an ascending `train` list of objects with `index`, `tokens` and
`sha256`. Supply the locally authorized DM4 data directory containing `tok/bpe8k/train-NNNNN.u16`,
the original `tok/bpe8k/val-00000.u16`, `bpt.json` and `tokenizers/bpe8k.json`. Keep the files fixed
from verification through consumption.

The allocator uses disjoint rank intervals and a stride coprime to the number of complete records.
Therefore it maps distinct ranks to distinct records even at full scale. Each shard uses a stride of
129 tokens, so neither training inputs nor targets cross record or shard boundaries. Repeat cycles are
bijections of their own trunk window IDs. This establishes positional nonoverlap for every fresh
stream. Exact duplicate document text across records or shards remains possible.

The next eligibility step is to obtain a complete authorized manifest with verified tokenizer and shard
lineage, and run the read-only local preflight. A successful local receipt verifies file contents and
the assignment. Full-scale execution still requires the preregistered trainer integration and runtime
checks.

```bash
E=experiments/42_matched_horizon_large_width_ladder_start_31Dec2026
python3 -B "$E/preflight42.py" --manifest "$WAVE5_MANIFEST" --root "$WAVE5_DM4_DATA"
```

## Reproduce the offline implementation checks

The inventory and preflight use Python 3.11's standard library. The forecast fixture test also uses
NumPy and the pinned repository fitter. The receipt-only preflight exits 2 and reports the capacity gap.

```bash
E=experiments/42_matched_horizon_large_width_ladder_start_31Dec2026
python3 -B "$E/test_design42.py" -v
python3 -B "$E/design42.py" | diff -u "$E/inventory.csv" -
python3 -B "$E/preflight42.py"
```

After eligible collection, pass a fit-only CSV with columns `width,start,step,arm,loss` and exactly four
terminal fresh observations for each of the six fit widths. The caller holds back the four target widths
until the exclusive-create receipt below is saved. The entry point rejects missing or
duplicate cells, any target row, earlier checkpoints, repeat rows and invalid losses.

```bash
python3 -B "$E/forecast42.py" "$FIT_ONLY_CSV" "$PREDICTION_RECEIPT"
```
