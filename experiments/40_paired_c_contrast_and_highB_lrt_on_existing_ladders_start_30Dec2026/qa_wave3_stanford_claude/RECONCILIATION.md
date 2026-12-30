# Light QA reconciliation: Experiment 40 (12-30-2026)

**Mode:** 1 model, 1 stage.
**Primary reviewer:** `stanford-claude` blocked by the 5-hour quota (`PRIMARY_BLOCKED.md`).
**Fallback reviewer:** `personal-codex` (`gpt-6.3-astra`, effort `ultra`, read-only).
**Review verdict:** FAIL, 4 major and 6 minor findings. Numbers and frozen hypothesis verdicts reproduced exactly.

No second model review was run. Verified findings were fixed and rechecked deterministically.

| # | Severity | Finding | Action |
|---|---|---|---|
| 1 | major | Manuscript reported `c=1` rejections without labeling the historical `B=500` budget | Fixed: E5 sentence, Table 2 caption, and Discussion now label `B=500`; Limitations keep the `B=1,999` values |
| 2 | major | `verify_exp40.py` trusted stored flags | Fixed: verifier now recomputes gates, high-`B` LRTs, paired contrasts, Holm tables, and H40 verdicts (`22/22 PASS`) |
| 3 | major | Paper verifier accepted swapped or unbound Exp 40 claims | Fixed: added contextual bindings for `B=500`, ordered `0.055`/`0.017`, paired `0.0060`/`0.0255` with Holm `m=2`, H40-2 `m=2`, and `misses 0.00125`; added a swap trap |
| 4 | major | H40-2 family and `PW✗` scope were unclear | Fixed: manuscript, ledger, and README now name Holm `m=2` and the frozen `0.00125` gate; Exp 39 `7/18` is scoped to the Experiment 39 manuscript |
| 5 | minor | Holm reject used `<=` and TOST used `1e-15` | Fixed in code to match the frozen `< 0.05` and `>=` rules; observed verdicts unchanged after recomputation |
| 6 | minor | Missing preregistered unit tests | Fixed: added `n=3` exact TOST hand example and planted `Delta_T` sign test (`5/5` pass) |
| 7 | minor | Stale `38 analyses` / `01--39` / `34--39` | Fixed to 40 |
| 8 | minor | Assessment PDF and historical-rejection wording | Fixed |
| 9 | minor | “Not stable to bootstrap resolution” ignored the seed change | Fixed: wording now names the registered `B=1,999` re-test and new seed |
| 10 | minor | Doc links used `brandomiranda/dark-matter` | Fixed to `brando90/dark-matter`. PREREG analysis plan unchanged |

**Retest:** `pytest` 5/5; `verify_exp40.py` 22/22; `VERIFY_PAPER_NUMBERS` 150/150 + 16 contextual bindings + 4 traps; `verify_release.py` PASS; ICML 11 pages with Impact and Disclosure on page 8.
