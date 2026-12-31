# Experiment 41 • Does the embedding effect transfer to larger models? • 12-30-2026

[Experiment](https://github.com/brando90/dark-matter/tree/main/experiments/41_large_width_count_and_fresh_tokens_start_30Dec2026) · [Results](results.md) · [Frozen plan](https://github.com/brando90/dark-matter/commit/b0276e47ac6330987cc8c45ec362bada888b083b) · [Execution record](CKPT_exp41.md)

**As of 12-30-2026.** Experiment 40 reused old losses. Here we train a new ladder and ask two questions. Does adding the embedding parameters to the count increase apparent evidence for a second power law? At the largest four widths, is the mean effect of continuing with fresh versus reshuffled data smaller than 0.030 reference nats?

**Result.** Fresh tokens reduced loss by 0.01765 reference nats on average (16 pairs), inside the registered margin. Including embeddings raised forecast error on every large width. The body-only control also rejected, blocking attribution of the curvature to embedding counts. See [the full result](results.md).

## What the intervention holds fixed

Each of the four largest Transformer widths has four new random starts. At step 160 the two continuations share the exact model and AdamW state. Both take 320 additional steps, including the same 80-step cooldown. One reads unused windows and one reshuffles the original windows twice. Within a start only the continuation data change. The same validation targets score both branches. All ten widths supply four fresh-data losses for the count comparison.

The model uses the untied dense Transformer from Experiment 36. It uses causal attention without rotary positions, root mean square normalization, and an 8,192-token vocabulary. The body excludes embeddings and normalization parameters. Full counting adds both embedding matrices. We fit one slow power plus a constant, then allow an additive faster term. In the plan, the fast exponent is p + q. Rounding to whole sequences per batch gives 0.0160–0.0185 tokens per body parameter. This variation is largest among the six fitting widths and could affect both curvature and extrapolation. Changes from earlier experiments include depth, batch size, schedule and token budget, so scale alone cannot explain a difference across studies.

## Reproduce the analysis without training

From the project root with Python 3.11, NumPy 2.2.6 and SciPy 1.16.3, run

```bash
E=experiments/41_large_width_count_and_fresh_tokens_start_30Dec2026
python -m pytest -q "$E/test_exp41.py"
python "$E/verify_numbers.py"
python "$E/plot41.py"
```

The verifier checks file hashes, regenerates training indices, replays both tests and forecasts, and independently enumerates sign flips. It recomputes residuals from the fitted coefficients in raw parameter units, using the original fitter. The binary training corpus is unnecessary for this step. The figure uses the committed summary. To regenerate the summary run `python "$E/analyze41.py"`. The bootstrap resamples simulated **ladders** for counting. The separate descriptive interval resamples paired starts within width for freshness. Only the forecasting check holds out widths.

## Reproduce training on a free GPU

Use the corpus preparation in [DM4](../dm4_embedding_ladder/prep.py). Supply the directory containing `bpt.json`, `tok/bpe8k/train-00004.u16` and `tok/bpe8k/val-00000.u16`. File hashes and the Experiment 36 trainer hash are pinned in `design41.py`. The [training sources](https://github.com/brando90/dark-matter/commit/97953dfafc1f3d424e76fd13384a4d4b875b5308) have a separate [checksum record](out/training_sources.json) reconstructed from Git after the run. Training used Python 3.11.11, PyTorch 2.11.0+cu130, NumPy 2.3.5 and one NVIDIA H200. Set `GPU`, `DATA` and a new `OUTPUT` directory, then run

```bash
bash "$E/launch.sh" "$GPU" "$DATA" "$OUTPUT" 2070
```

The wrapper checks the selected device is empty, caps wall time in seconds and prints device occupancy at exit. A restart skips saved cells. Keep new results separate from archived observations. Window indices are reproducible. GPU arithmetic can vary across runs. The validation set comes from a different shard, with no guarantee against duplicated text across shards.

## Paper dependency

The manuscript Makefile uses `plot41.py` and `supplement41.py`. Its number verifier reads this folder's summary, so keep this experiment at its numbered path. Run `python "$E/supplement41.py"` to regenerate the extended draft's endpoint tables. The 40-start denominator counts each shared trunk once, even when we evaluate two continuations.
