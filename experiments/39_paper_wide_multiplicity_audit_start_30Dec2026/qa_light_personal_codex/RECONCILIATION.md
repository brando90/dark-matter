# Light QA reconciliation (12-30-2026)

Light QA: 1 model, 1 stage, opposite family (personal Codex `gpt-6.3-astra`, `xhigh`, read-only). Verdict **PASS_WITH_FIXES**: 0 critical, 5 major, 4 minor. All 9 findings were fixed. Codex independently confirmed 7/18 and 8/18, the no-dedup 8/20 and 9/20 counts, both verdicts, the "permutation" label, and byte-for-byte reproduction of all four outputs.

| # | Severity | Finding | Fix |
|---:|---|---|---|
| 1 | MAJOR | Regex misses compact table forms (`p\!=\!.750`, `p_{18}\!=\!7.6e-6`) and untagged Table 4 values `.020`, `.015`; "all 40 main-text p-values" overstates coverage | Manuscript, README, results, assessment and fragment now say "40 distinct entries that match a fixed syntax". Post-hoc adds `.020`, `.015` (the two compact forms repeat tests already counted). Post-hoc result: 7/19 Holm, 7/19 BY, same seven survivors |
| 2 | MAJOR | `0.00781` is E5 `cool@10,20`, not Porian; pooled `0.0033` LRT is at fitted `c ≈ 0.0165` and also rejects at `c=0`; raw TOST `0.0060` not named | Manuscript sentence and records relabeled: "Porian 9-width and E5 10-model splits", "pooled fitted-`c` LRT rejection (`p=0.0033`)" separated from the `c=1` rejections, and "`p_TOST=0.0060`, `p_Holm=0.0180`" named |
| 3 | MAJOR | README rank 2: `0.0100` fails only post hoc; factorial incomplete at five larger widths; 2.30×–17.11× comes from Exps 31 and 36 | Rank 2 row rewritten accordingly |
| 4 | MAJOR | README rank 15: `≤ 0.0459` holds only for Porian and E5 | Restricted, with Chinchilla 0.2061 and Exp 29 0.3873/0.4325 listed |
| 5 | MAJOR | 18 "claims" double-counts tests; Holm cannot fix selective reporting; #1 blocker needs a direct convention contrast and enough bootstrap resolution | "Entries" everywhere; selective-reporting caveat added; #1 blocker now specifies a paired `c=1` vs `c=0` contrast and B ≥ 1,999 draws |
| 6 | MINOR | Exp 33 is 8 + 8 runs; Exp 13 deficit 0.049 (fixed `c=3`: 0.033); DM-5 no-gain only at ≥10× | README rows 14, 17, 18 corrected |
| 7 | MINOR | Post-hoc leaves StripedHyena `0.750`/`1.000` unmerged without saying why | Documented in `posthoc_sensitivity.py` and `results.md` (the adjusted key also stands for the line-288 test) |
| 8 | MINOR | Verifier passed after in-memory corruption; tolerance-based headline lookup | `run_exp39.compute()` added; `verify_exp39.py` now compares `summary.json` and the post-hoc file to a fresh recomputation and checks CSV flags independently; exact normalized keys for lookup. A corrupted `summary.json` now fails (9/10) |
| 9 | MINOR | Six README links use lowercase `results.md` for files tracked as `RESULTS.md` | Exps 27–31 and 33 links fixed; all ranked-table links now match tracked paths |

Pre-registered results (`out/summary.json`, `out/pvalues.csv`) are byte-identical before and after these fixes. Only `out/posthoc_sensitivity.json` changed.
