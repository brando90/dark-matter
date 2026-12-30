# Codex Light QA review (personal-codex, gpt-6.3-astra, xhigh, read-only), 12-30-2026

Scope: commits bdd2b0c..a75bae7. Verbatim final message:

1. **MAJOR — `run_exp39.py:26–29,57–58`; `00_main_icml2027.tex:157–158,332–333,362,412`.** The regex misses `p\!=\!.750` and `p_{18}\!=\!7.6\mathrm{e}{-6}`. The tables also contain untagged p-values `.020` and `.015`, outside the frozen syntax. No false matches in the frozen blob. Replace “all 40 distinct main-text p-values” with “40 distinct entries matching the preregistered syntax.” Report expanded extraction separately.

2. **MAJOR — `00_main_icml2027.tex:362`; `experiments/39_*/results.md:57`.** Two incorrect failure labels. The 10-model test (`0.00781`) is E5 `cool@10,20`, not Porian (`36_*/results.md:54`). The pooled `0.0033` likelihood-ratio test used fitted `c≈0.0165`, and also rejects at `c=0` (`24_*/run_real.py:151–152`, `results/summary.json:258–269`). Separate it from the `c=1` failures. Explicitly name raw TOST `0.0060` alongside adjusted `0.0180` to account for all 11 failed entries.

3. **MAJOR — `README.md:27`.** `0.0100 PW✗` appears only in the post-hoc sensitivity. Mark `0.0459` as the primary failure and `0.0100` as post-hoc. The claimed 10-width × 3-vocabulary × 2-tying factorial is incomplete at the five larger widths. The `2.30×–17.11×` range comes from Experiments 36 and 31. Cite them separately.

4. **MAJOR — `README.md:40`.** The anchored upper-limit claim `≤0.0459` omits Chinchilla (`0.2061`) and both Experiment 29 ladders (`0.3873`, `0.4325`). Restrict it to Porian and E5 (`30_*/RESULTS.md:19–25`).

5. **MAJOR — `README.md:47,50–51`; `experiments/39_*/results.md:58`.** The 18 entries include repeated representations of individual tests. Calling them 18 significance claims overstates the denominator. Holm cannot remedy selective reporting. The proposed confirmation also needs a direct comparison of accounting conventions. Rejection versus non-rejection alone cannot establish a spurious effect. Preregister that contrast, power and bootstrap resolution. The existing 199/500-draw procedures cannot attain `0.00125`.

6. **MINOR — `README.md:39,42–43`.** Experiment 33 used eight factorial runs plus eight convolution runs. Experiment 13's fitted-count deficit is `0.049` nats, whereas fixed `c=3` gives `0.033`. Restrict DM-5's no-gain conclusion to extrapolation ≥10× (`RESULTS_dm5.md:33–49`).

7. **MINOR — `posthoc_sensitivity.py:27–31`; `results.md:45`.** The post-hoc analysis is clearly labeled and preserves both verdicts, but misses the StripedHyena raw/adjusted pair `0.750/1.000` at line 167. Document the exception because the adjusted key also represents another test at line 288.

8. **MINOR — `verify_exp39.py:15–31`; `run_exp39.py:149–152`.** The verifier passed 10/10 after I corrupted the failure list, headline decision, SHA-256 and no-dedup BY count in memory. Recompute every summary field and compare against frozen extraction. Replace absolute-tolerance headline lookup with exact normalized keys.

9. **MINOR — `README.md:28–29,34,39–40`.** Six GitHub links use lowercase `results.md` where Git tracks uppercase `RESULTS.md`. Correct Experiments 27–31 and 33.

**Verified:** All four output files reproduce byte-for-byte. Independent Holm/BY calculations confirm 7/18 and 8/18, no-dedup 8/20 and 9/20, and post-hoc 7/17 and 7/17. H39-1 **NOT SUPPORTED** and H39-2 **SUPPORTED** follow the frozen rules. “Permutation” is correct (`2/10! = 5.51×10⁻⁷`). The seven survivors and Appendix row 39 numbers check out. ICML 5/10, TMLR 7/10, Award NO and the proposed blocker agree with the assessment’s line 53. Six tests passed, one optional dependency skipped. Read-only throughout.

**TLDR-end:** [dark-matter: Light QA of bdd2b0c..a75bae7] **PASS_WITH_FIXES** — 1 model, 1 stage.
