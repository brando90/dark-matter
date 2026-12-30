# Checkpoint: Experiment 39 and Wave 3b wrap-up (12-30-2026)

- **State:** Experiment 39 (`experiments/39_paper_wide_multiplicity_audit_start_30Dec2026/`) is COMPLETE. Prereg `bdd2b0c`; results, manuscript sentence, Appendix A ledger row, mega report fragment, ranked README table and numeric verdict all landed on `origin/main`.
- **No cluster jobs.** No GPU used, `$0.00` spend, nothing to harvest.
- **Verify again:** `source $HOME/uv_envs/dark-matter2/bin/activate && cd experiments/39_paper_wide_multiplicity_audit_start_30Dec2026 && python run_exp39.py && python posthoc_sensitivity.py && python verify_exp39.py` and `make -C latex/icml2027_dark_matter verify PYTHON=$HOME/uv_envs/dark-matter2/bin/python`.
- **Next (#1 blocker):** write `experiments/40_.../PREREG.md` for a GPU confirmation of (a) a direct paired `c=1` vs `c=0` contrast of second-term LRT statistics or false-rejection rates on the same ladders and (b) the ±0.030-nat fresh-token TOST, at least 4 widths above 113.5M body parameters on free `mercury` A4000s, powered for p < 0.00125 with B >= 1,999 bootstrap draws. Check Whale, `nvidia-smi` and `squeue` first, and tear down every server with a `trap ... EXIT`.
- **Leftover:** the mega-report builder warns that `latex/` is the old report location (Rules 49 and 93). Moving it means changing `verify_release.py`'s paths first; not done.
