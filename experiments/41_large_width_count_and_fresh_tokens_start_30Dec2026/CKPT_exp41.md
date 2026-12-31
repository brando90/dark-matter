# Experiment 41 checkpoint • 12-30-2026

[Checkpoint](https://github.com/brando90/dark-matter/blob/main/experiments/41_large_width_count_and_fresh_tokens_start_30Dec2026/CKPT_exp41.md)

**As of 12-30-2026.** Codex (vals-codex / codexd-vals) owns execution and mail. Parent ffa76a9. No new paid spend. Start 20:44 Central, stop cluster collection before 21:29. Attempt one free skampere2 H200 (index 6 at preflight) or available skampere1 A100s (0, 1), one worker per free device. Expect under 40 GiB per worker, sustained matrix compute on larger widths, roughly 10–30 minutes, throughput unknown. Use node-local or memory-backed output, read data only from shared storage. No inference servers. Recheck occupancy immediately before launch. No active job yet. Next step is the frozen sanity check then training.

**As of 12-30-2026 20:51 Central.** [Plan b0276e4](PREREG.md) and trainer 97953df verified on origin/main. Gateway and all five existing sockets checked. Slurm queue empty on ilc (squeue unavailable directly on these nodes). All 20 Mercury devices busy. Used only skampere2 H200 6 at 0 MiB before launch. Shared DFS near capacity so data read-only, output on local disk with 7 TiB free. Unrelated CLI and symlink warnings do not affect Python. One bounded foreground worker, PID 2602221, no server. First family 54.39 s, peak allocated 19,671,759,872 bytes. Observed 100% utilization. START sent and verified, To only. Light QA pinned to Stanford Claude with the requested Grok fallback.

Harvest from the project root with the existing connection. Do not launch another writer.

```bash
E=experiments/41_large_width_count_and_fresh_tokens_start_30Dec2026
mkdir -p "$E/raw"
ssh skampere2 'cd /lfs/skampere2/0/brando9/dm41_wave4 && tar cf - raw/*.json' | tar -C "$E" -xf -
```

**As of 12-30-2026 20:58 Central.** 21/40 starts harvested, no failures. Source b690e38 includes frozen analysis. The script-style legacy tests run separately because Experiment 16 exits during pytest collection. All 49 pytest cases passed with the optional statsmodels dependency. Experiment 40 verifier passed 22/22. On the Mac, the untouched Experiment 16 golden comparison exceeded its tolerance in all 11 cases, while its direct differential test matched 38/38. Rechecked the original golden file on Linux x86-64 with Python 3.13.3, NumPy 2.5.3 and SciPy 1.18.1. All 107/107 numbers matched exactly. No reference data or estimator changes.

**As of 12-30-2026 21:04 Central.** Training complete. 40/40 starts and 56/56 scores, exit 0, no active jobs. GPU 6 was at 0 MiB and 0% utilization after exit. All 41 downloaded files matched the remote checksums. Full analysis replay, independent enumeration and numeric checks passed. H41a fails both the paired threshold and the body-only control. H41b passes for this short schedule. [Results](results.md). Next steps are typesetting and Light QA.

**As of 12-30-2026 21:13 Central.** Results commit 69b4321 and draft 3d13331 landed. The single requested review is of that draft. The personal Drive document was updated and exported for verification. Its original 8,970-character text was preserved and the dated update appeared once. The staged cluster directory was removed after verifying downloads and process exit. [Job log](out/training.txt) records memory release on exit. A separate check showed GPU 6 at 0 MiB and 0% utilization. The temporary legacy worktree is gone.

**Replay across versions.** Mac analysis used Python 3.11.6, NumPy 2.2.6 and SciPy 1.16.3. The alternative Python 3.13.5, NumPy 2.5.3 and SciPy 1.18.1 setup reproduced everything except the final digits of four binomial interval endpoints (largest absolute difference 8.52 × 10⁻¹⁴). The verifier allows 10⁻¹² only on those endpoints. All decisions, counts and p-values still require exact equality. Both environments passed. The registered protocol and saved data are unchanged.

**As of 12-30-2026 21:20 Central.** [Review and resolution](qa/RECONCILIATION.md) complete, 1 model, 1 stage. Final deterministic checks passed for Experiment 41, including replay on both Python versions. 50 pytest cases passed in the split suite. The legacy Mac golden-file exception above remains. The paper has eight pages of main text, the extended paper adds all 56 observations, and the 42-page report includes the new section. No active jobs, staging directory or further harvest. The historical harvest command above is obsolete.

To verify from the project root, run `python experiments/41_large_width_count_and_fresh_tokens_start_30Dec2026/verify_numbers.py` and `make -C latex/icml2027_dark_matter verify` after building the technical report. The next scientific question is [the full 12-to-36-token replication](../../README.md#falsifiable-readiness-verdict-12-30-2026). It needs a separate plan, more distinct tokens and substantially more training time.
