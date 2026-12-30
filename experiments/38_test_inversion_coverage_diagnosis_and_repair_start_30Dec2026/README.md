# Experiment 38: Smallest-Width Leverage Diagnosis and Calibrated Restricted-Null Wild-Cluster Repair of Profile-LRT Test-Inversion Undercoverage (12-30-2026)

**As of 12-30-2026.** Pre-registered zero-GPU statistical derisking experiment diagnosing why Experiment 32's profile likelihood-ratio test (LRT) inversion under-covered (`86.5%–89.0%` vs. nominal `95%`) in Experiment 36A's correlated-branch heteroskedastic simulations, and testing whether symmetric optimization + restricted $H_0(\Delta_0)$ residuals + Webb 6-point wild-cluster weights (`Restricted-Webb-WC`) restores nominal coverage without collapsing power.

- **Pre-registration:** [`PREREG.md`](PREREG.md) (committed and pushed to `origin/main` before writing or running `run_exp38.py`, per ICML 2027 Scientific Rigor 12)
- **Results:** [`results.md`](results.md)

## Run from repository root

```bash
source "$HOME/uv_envs/dark-matter2/bin/activate"
python experiments/38_test_inversion_coverage_diagnosis_and_repair_start_30Dec2026/run_exp38.py
python -m pytest -v experiments/38_test_inversion_coverage_diagnosis_and_repair_start_30Dec2026/test_exp38.py
```
