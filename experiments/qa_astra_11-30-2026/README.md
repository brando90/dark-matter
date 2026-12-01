# Mega QA, 11-30-2026: GPT-6 Astra (ultra) review of the experiment folders

Reviewer harness and model: Codex CLI, `gpt-6-astra`, reasoning effort ultra, Vals account (Brando's plan), run on skampere1 by ub9sc (Claude Code, Sonnet 5.5, orchestration), 11-30-2026 15:00 to 16:45 PST, against commit 91f92f5. The reviewer recomputed headline numbers from the committed raw outputs and made no repository changes. Prompts: same template for each group, scope below.

| group | scope | report |
|---|---|---|
| g1 | experiments 01 to 10 (Grok) and the README/RESULTS statements about them | [g1.md](g1.md) |
| g2 | 12 (E1) and 13 (E3) | [g2.md](g2.md) |
| g3 | 14 (E2) and 15 (E4) | [g3.md](g3.md) |
| g4 | 16 to 19 and MEGA_QA_11-27-2026.md | [g4.md](g4.md) |
| g5 | 11 (E5 phase 1) and dm4_embedding_ladder; reviewed the 85-row interim, main later moved to 92 rows | [g5.md](g5.md) |

The reports are kept as the reviewer wrote them. Each finding was then re-checked by ub9sc against the raw outputs (Claude Code, Sonnet 5.5) and the written claim fixed, or listed as unverifiable here (no raw output to check, or only the original run could show it). No raw output was changed and no science re-run. Fix commits: 1ea48ca (g2), 8cbdf78 (g3), 0e7233b (g1), 550cc6e (g4), e283f1f (g5; a real bug in analyze.py fixed and the 1,000-refit analysis rerun, no c, Wald, dBIC, bootstrap or T0 number changed).

Unverifiable by design (kept in the text as written): per-experiment run durations and "fixed before scoring" claims where no log or timestamp was committed; external-paper attributions (no network in review); the E16 Pythia bootstrap p-value 0.542 (no saved draws; a different environment gave 0.547); folder 06 fit values (no saved outputs).

Summary Doc (Brando, 11-30-2026): https://docs.google.com/document/d/1hvXLjlugTtL43vpQFYXEmLCTzoXs1ZO5NVHSlTETiKU/edit
