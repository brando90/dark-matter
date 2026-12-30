# Verdict: **FAIL**

**Light QA — 1 model, 1 stage.** The Experiment 40 calculations reproduce exactly, and all three reported hypothesis verdicts are correct. The manuscript still overstates the evidence, and both verification scripts accept materially incorrect results.

I found **no fabricated Experiment 40 numbers, evidence of post-hoc seed changes, multiplicative scaling-law substitution, or ICML anonymity leak.**

## Findings

1. **MAJOR — The manuscript still claims both arms reject without identifying the historical bootstrap budget.**  
   `latex/icml2027_dark_matter/00_main_icml2027.tex:184,207,324,352`

   The manuscript states:

   - “on both 10-width arms, $c=1$ rejects ($p=0.0459$ and $0.0100$)”
   - “Counting embeddings ($c=1$) creates spurious LRT rejections”
   - “triggers false LRT rejections on Porian and \texttt{E5}”

   The first statement describes the historical `B=500` analysis, but the manuscript never labels it `B=500`. At `B=1999`, the untied arm gives `p=0.055` and fails ordinary significance. The Limitations addition at line 361 correctly reports the new values, but leaves these earlier categorical claims intact. The paired result also cannot establish that the empirical rejections are false positives.

2. **MAJOR — The experiment verifier does not perform the preregistered recomputation.**  
   `PREREG.md:69`, `verify_exp40.py:21–38`

   The frozen requirement says “recomputes `out/summary.json` from the frozen inputs and checks G40-1 / G40-2.”

   The verifier trusts the stored gate flags, checks array lengths, and recomputes only two equivalence-test values. It never recomputes the likelihood-ratio tests (LRTs), paired statistics, Holm adjustments or hypothesis decisions.

   **Demonstrated failure:** I changed the following values simultaneously in memory.

   | Field | Saved | Deliberately corrupted |
   |---|---:|---:|
   | G40-1 untied `c=1` p | 0.045908 | 0.5 |
   | High-B untied `c=1` p | 0.055 | 0.0005 |
   | Tied paired p | 0.0255 | 0.9 |
   | Paired Holm p-values | [0.012, 0.0255] | [0.9, 0.9] |
   | H40-2 | SUPPORTED | NOT SUPPORTED |
   | H40-3 | NOT SUPPORTED | SUPPORTED |

   The verifier still returned **`10/10 PASS`**. The original saved results are correct, as established by my separate recomputation.

3. **MAJOR — The paper verifier accepts reversed or fabricated Experiment 40 claims.**  
   `latex/icml2027_dark_matter/verify_paper_numbers.py:205–214,240–244`

   Most Experiment 40 checks search for numbers anywhere in the manuscript. They do not bind each number to its arm, analysis or decision.

   I tested these mutations independently in memory.

   | Deliberately incorrect manuscript text | Verifier |
   |---|---|
   | Swap `0.055` and `0.017` in Limitations | PASS, 150/150 |
   | Change ledger paired values to `0.70/0.80` | PASS, 150/150 |
   | Change H40-2 to “supported paper-wide” | PASS, 150/150 |
   | Change `B=1,999` to `B=199` | PASS, 150/150 |
   | Change “misses 0.00125” to “clears 0.00125” | PASS, 150/150 |

   The reported `150/150` token count is genuine. Its coverage is insufficient to certify the scientific claims.

4. **MAJOR — The multiplicity reporting obscures which family supports H40-2.**  
   `00_main_icml2027.tex:360–361,412`, root `README.md:22,27`, `PREREG.md:48,52–55`

   The ledger says “H40-2 supported within experiment” without identifying the two-test family. Under the preregistered primary **five-test** family, the tied paired contrast has adjusted `p=0.051` and fails. Both arms pass only under the separately specified **two-test** family.

   The README also defines `PW✗` as failure of Experiment 39’s actual paper-wide Holm correction, then applies it to Experiment 40. Experiment 40 explicitly did not recompute that family. Its `0.00125` gate is the frozen first Holm cutoff.

   I independently applied Experiment 39’s extraction code to both manuscript versions.

   | Manuscript | Distinct entries | Below 0.05 | Holm survivors |
   |---|---:|---:|---:|
   | Frozen `22ee157` | 40 | 18 | 7 |
   | Current working tree | 43 | 20 | 7 |

   The historical `7/18` remains valid for the frozen manuscript. The current manuscript needs that scope stated explicitly.

5. **MINOR — H40-2 implements a different boundary from the frozen rule.**  
   `PREREG.md:55`, `run_exp40.py:69–78,265–272`

   The preregistration requires both adjusted p-values **`< 0.05`**. The code uses `<=` in `holm_reject()` and derives H40-2 from those decisions.

   A reproducible counterexample is raw p-values `[0.025, 0.0255]`. Both adjusted values equal `0.05`, yet the implementation returns `[True, True]`. These values are attainable with `B=1999`.

   This discrepancy does not change the observed verdict. The exact sign-flip code also introduces an undeclared `1e-15` tolerance at line 189, which I confirmed has no effect on these 12 pairs.

6. **MINOR — Two preregistered unit tests are missing.**  
   `PREREG.md:68`, `test_exp40.py:21–39`

   The preregistration promises an exact sign-flip TOST on a hand-computed three-observation example and a planted-ladder `Delta_T` sign test.

   The actual tests check one one-sided three-observation example, a four-observation TOST without a known expected p-value, and `T >= -1e-9` on a smooth ladder. No test computes the paired contrast or checks its sign.

   This also weakens the manuscript’s assertion at line 88 that “every inferential estimator is gated by synthetic null-calibration and planted-signal controls.”

7. **MINOR — The manuscript and assessment contain stale experiment counts.**  
   `00_main_icml2027.tex:67,377,381,412`, `docs/PROJECT_STATE_AND_ICML2027_ASSESSMENT_12-30-2026.md:16`

   The conflicting strings are:

   - “38 analyses”
   - “all 40 analyses”
   - “Master ledger of Experiments 01--39”
   - “Experiments 34--39 have prospectively committed analysis plans”

   Table 5 actually includes Experiment 40, which has a committed preregistration. I confirmed the stale caption also appears on page 11 of the rendered PDF.

8. **MINOR — The assessment contradicts itself about the PDF and historical rejection.**  
   `docs/PROJECT_STATE_AND_ICML2027_ASSESSMENT_12-30-2026.md:5,39,60`

   - Line 5 correctly reports References beginning on page 9 and 26 underfull warnings.
   - Line 39 incorrectly reports References beginning on page 8 and 25 warnings.
   - Line 60 says “the published `B=500` value `0.0459` no longer rejects at `0.05`”. That historical value still rejects. The new `B=1999` value `0.055` does not.

9. **MINOR — The instability interpretation needs a Monte Carlo qualification.**  
   `results.md:41,86`, root `README.md:28,48`

   The claim “not stable to bootstrap resolution” is stronger than the comparison establishes because both the bootstrap budget and random seed changed.

   Exact binomial 95% intervals for the underlying bootstrap exceedance probability are:

   - Historical untied arm, `22/500` — `[0.0278, 0.0659]`.
   - New untied arm, `109/1999` — `[0.0450, 0.0654]`.

   Both intervals include `0.05`. The observed decision changed between the two registered calculations. These intervals quantify simulation uncertainty, excluding training-data uncertainty.

10. **MINOR — Experiment document links use an inconsistent repository owner.**  
    `PREREG.md:3`, experiment `README.md:3`, `results.md:3`

    All three contain `github.com/brandomiranda/dark-matter/`. The configured Git origin and technical-report fragment use `github.com/brando90/dark-matter/`. I did not verify whether GitHub redirects the former URLs.

## Independently recomputed numbers

### Preregistration and controls

The local Git evidence supports the claimed freeze ordering on 12-30-2026.

| Event | Time, CST |
|---|---|
| Preregistration commit `40ce364` | 16:09:31 |
| Recorded push to `origin/main` | 16:09:35 |
| Analysis script creation | 16:10:04 |
| Summary creation | 16:11:13 |

The preregistration Git blob and working-tree file match exactly. The frozen commit contains no Experiment 40 analysis script or output, and its results file says “none yet.”

I verified all four high-resolution seeds `202612300`, `202612301`, `202612310`, `202612311`, both paired seeds `202612400`, `202612401`, and historical seed `20261225`.

**Both control gates pass.** I also reran the complete Experiment 40 analysis with its output captured in memory. The resulting JSON matched all **4,502 bytes** of the saved `out/summary.json`.

### Likelihood-ratio tests

Each arm contains the ten preregistered widths. The maximum observed body count is 113,541,120 parameters.

| Arm | c | T | Historical B=500 | New B=1999 |
|---|---:|---:|---:|---:|
| Untied 50k | 0 | 0 | 1.000 | 1.000 |
| Untied 50k | 1 | 5.776594 | 23/501 = 0.045908 | 110/2000 = 0.055 |
| Tied 8k | 0 | 0 | 1.000 | 1.000 |
| Tied 8k | 1 | 7.079714 | 5/501 = 0.009980 | 34/2000 = 0.017 |

### Paired contrast and multiplicity

I independently generated the paired bootstrap draws under the fitted body-only one-term null, using identical simulated losses at both parameter counts.

| Test | Raw p | Holm m=2 | Holm m=5 |
|---|---:|---:|---:|
| Untied high-B LRT | 0.055 | — | 0.055 |
| Tied high-B LRT | 0.017 | — | 0.051 |
| Untied paired, ΔT=5.776594 | 12/2000 = 0.0060 | 0.0120 | 0.024 |
| Tied paired, ΔT=7.079714 | 51/2000 = 0.0255 | 0.0255 | 0.051 |
| Exact equivalence test | 0.00439453125 | — | 0.02197265625 |

**Zero of the five raw p-values clear `0.00125`.**

### Fresh-token equivalence

I independently reconstructed all 12 differences from Experiment 36C-1 and enumerated all 4,096 sign assignments.

| Quantity | Recomputed |
|---|---:|
| Mean difference | −0.022058848440870433 nats |
| Standard error | 0.00264409609691318 |
| Equivalence margin | ±0.030 nats |
| Original t-based TOST p | 0.006003842239284 |
| Exact lower p | 18/4096 = 0.00439453125 |
| Exact upper p | 1/4096 = 0.000244140625 |
| Exact TOST p | 0.00439453125 |

### Frozen hypothesis decisions

| Hypothesis | Correct verdict | Saved verdict |
|---|---|---|
| H40-1 | NOT SUPPORTED | Matches |
| H40-2 | SUPPORTED under Holm m=2 | Matches |
| H40-3 | NOT SUPPORTED | Matches |

## Other checks

| Check | Result |
|---|---|
| Additive scaling-law form | PASS |
| Experiment 40 numerical values in results and technical-report fragment | PASS |
| ICML source and PDF anonymity | PASS |
| Ranked README order | PASS, ranks 1–19, Experiment 40 ranked second |
| Controlled training totals | PASS, 396 distinct runs and 420 endpoints |
| ICML 5/10, TMLR 7/10, Award NO | Consistent across the reviewed verdicts |
| Larger-scale GPU confirmation remains the #1 blocker | PASS |
| Unit tests | 4/4 passed |
| Experiment verifier | 10/10 passed, coverage deficient |
| Paper verifier | 150/150 passed, coverage deficient |
| Release verifier | PASS, 11 ICML pages, 41 technical-report pages |
| `git diff --check` | PASS |

I inspected the rendered ICML pages, extracted text, source, PDF metadata, annotations and decoded streams. The PDF author is “Anonymous Authors.” No identifying project-author names, local filesystem paths or repository commit hashes were found.

Reviewed PDF — :codex-file-citation{path="/Users/brandomiranda/dark-matter/latex/icml2027_dark_matter/00_main_icml2027.pdf" purpose="source"}

## What I did not check

- No new training or larger-scale GPU experiment.
- No independent implementation of the underlying nonlinear optimizer. My independent bootstrap calculation reused the repository’s prescribed fitter.
- No exhaustive reproduction of every historical experiment unrelated to Experiment 40.
- No external verification of GitHub redirects, external registration, spending receipts or venue acceptance probabilities.
- No PDF rebuild. I inspected the existing builds and verified their freshness and byte parity.
- No edits, commits or pushes. The analysis scripts and summary were untracked in the reviewed working tree.

**TLDR-end:** [dark-matter: Experiment 40 Light QA] **FAIL — 4 major and 6 minor findings.** The numerical results and frozen hypothesis verdicts reproduce exactly. The manuscript overclaims and verification gaps prevent acceptance.
