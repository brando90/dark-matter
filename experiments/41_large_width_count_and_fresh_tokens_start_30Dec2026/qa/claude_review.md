**Light QA, Experiment 41 (`experiments/41_large_width_count_and_fresh_tokens_start_30Dec2026/`), revision 3d13331.** One reviewer, one pass (1 model, 1 stage).

## Verdict

**Pass with minor fixes. Nothing blocks.** The trainer, data streams, raw scores, statistics and recorded decisions match the plan as committed (H41a not supported, H41b supported, joint confirmation failed). Every number I checked by hand matched. One paper paragraph misreads why the forecasts miss.

**Limits of this review.** I had no shell, so I did not run `pytest`, `verify_numbers.py`, `analyze41.py --check` or `verify_release.py`. I also could not diff against ffa76a9 or byte-compare `PREREG.md` with plan b0276e4. All checks below come from reading the files at HEAD (tracked files were unchanged at session start) and from hand arithmetic.

## Findings, most severe first

**Medium**

1. **The paper gives the wrong explanation for the forecast miss** (`latex/icml2027_dark_matter/00_main_icml2027.tex:533-536`).
   - "Changing the count reduces one source of forecast error" is ambiguous about direction (the body-only count gave the lower error). It also blames embeddings for error, but that comparison rests on four targets, the plan calls it descriptive, and the failed control blocks that kind of conclusion.
   - Line 536 lists "a second term" as a possible cause of the systematic over-forecast. Both fitted laws keep all coefficients nonnegative, so the drop in loss per unit of log size can only shrink as models grow. In the data it shrinks from about 0.62 to 0.35 nats, then rises back to 0.61–0.66 over the three largest steps. That is several standard errors, judging from the per-width seed spread.
   - So a fast second term can explain the small-width curvature (the failed control) but not the large-width miss, which has the opposite sign.
   - Fix [p 8/10]: separate the two explanations and rephrase the count comparison as descriptive.

**Low**

2. **The fresh-token gain grows with width, and nothing says so** (`out/summary.json:118-123`; `results.md:28-31`; paper `:498-504`).
   - Width means are −0.0151, −0.0169, −0.0173 and −0.0213 nats. The descriptive interval's lower end (−0.0228) is 76% of the margin.
   - The sign test assumes one common shift. A width-dependent shift weakens that assumption and limits how far "equivalence" carries to larger models.
   - Fix [p 6/10]: add one descriptive sentence.
3. **`results.md:16` says "Both comparisons pass two-test Holm alone."** H41a's Holm-adjusted p means little because its control gate failed. Fix [p 5/10]: qualify or drop the sentence.
4. **Two adjacent paper statements look contradictory** (paper `:366` vs `:378`). The Experiment 39 audit line "fresh-token equivalence do[es] not survive" sits right before the Experiment 41 equivalence result. Fix [p 5/10]: name the experiment each refers to.
5. **Rounded batch sizes vary the token budget across the six fitting widths.** `round(d³/64)` moves tokens per body parameter from 0.0160 (width 384) to 0.0185 (width 320). The README reports the range but not that it may drive the small-width curvature both tests depend on. Fix [p 4/10]: one sentence in the README and appendix.
6. **The reproduction scripts are fragile and partly self-checking.**
   - `verify_numbers.py:26` and `analyze41.py:170` require bit-exact equality with the saved summary. `CKPT_exp41.md:17` already records a Mac-versus-Linux golden-file mismatch for Experiment 16.
   - The "independent" T0/T1 check (`verify_numbers.py:58-60`) uses the same fitting module as the analysis.
   - Fix [p 4/10]: compare floats with a tolerance and keep the exceedance counts exact.
7. **The freshness interval is somewhat too narrow.** Resampling 4 pairs per width (`analyze41.py:95-98`) understates spread by roughly 13%. It follows the plan and is labeled descriptive, so this is a note, not an error.
8. **Old build files sit next to the current ones.** `latex/icml2027_dark_matter/00_main_icml2027.aux:75` and `.log:783` describe an 11-page build with a ledger of Experiments 01–35. `.gitignore:67,273` excludes only `*.log` and `_build/`, so the `.aux`/`.bbl`/`.out` files are probably tracked. Fix [p 3/10]: delete or ignore them.
9. **Receipts pin only the Experiment 36 trainer** (`train41.py:109`). `train41.py` and `design41.py` themselves are traceable only through git history.
10. **Repository anonymity.** `README.md:3`, `results.md:3`, `CKPT_exp41.md:5-14` and `latex/results/41_large_width_count_and_fresh_tokens.tex:38` contain identifying links, host details and paths. This is fine for the repository but must not go into anonymous supplementary code.
11. **Older text inconsistency, not from this wave.** The abstract says 86.5–89.0% (`:53`) and the introduction says 86.5–90.0% (`:74`).

## Checked and consistent

- **Shared optimizer state.**
  - At step 160 the model and AdamW state are deep-copied (`train41.py:83`).
  - The repeat branch restores them and asserts identical weights and a step count of 160 (`:86-90`). The fresh branch continues from the live state.
  - Training uses no dropout or random draws, so running the fresh branch first does not matter.
- **Counts and data streams.**
  - The model's count is asserted against 13dw² and 16,384w (`train41.py:70`).
  - The window permutation range, three disjoint blocks, equal tokens per branch and the repeat branch's two reshuffles are all correct (`design41.py:26-34`).
  - Window fingerprints are regenerated and checked when results load (`analyze41.py:44`). The learning-rate schedule matches the plan.
- **Raw observations.** 41 files are listed in the checksum manifest. I recomputed the width-14 and width-17 fresh means, all 8 of their paired differences, and the pooled mean of −0.017655 from the raw files; all match `summary.json`.
- **Statistics.**
  - The likelihood-ratio statistic is T = 10·log(RSS1/RSS2), and the bootstrap noise uses sqrt(RSS1/7) with draws shared across both counts.
  - Tail p-values use (k+1)/4000. The sign enumeration over 65,536 patterns uses the 1e−12 tie tolerance.
  - The two-test Holm values are 0.009 and 0.000854. Gate logic is in `analyze41.py:127-138`.
  - The control's Monte Carlo interval [0.0220, 0.0322] lies entirely below 0.05, so the control failure is not simulation noise.
- **Forecast split.** Only the six smaller widths reach the fitter (`analyze41.py:103-109`, tested at `test_exp41.py:65-73`). Signed errors, the root mean square errors (0.21952 vs 0.26147) and the sensitivity values match.
- **Page limits and anonymity.**
  - The current build is 12 pages. The body, Impact Statement and AI disclosure end on page 8, references start on page 9, and Appendix D is page 12.
  - The supplementary endpoint tables appear only in the 13-page extended version.
  - The paper sources contain no identifiers, and pages 8, 9 and 12 of the PDF show nothing identifying.
- **Index files.** Experiment 41 is listed in `experiments/RESULTS.md:114` and `experiments/README.md:55`.

**TLDR-end:** [dark-matter: Wave 4 Light QA] Pass with minor fixes: no blocking issues. The Medium fix is to reword `00_main_icml2027.tex:533-536`, since nonnegative laws cannot produce the over-forecast; ten Low items follow. The verifiers were not run (no shell in this session).
