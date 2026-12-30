# Experiment 37: complete-grid inversion audit — 12-30-2026

**As of 12-30-2026.** This tests whether numerical inversion itself can exclude margins that its underlying test accepts, addressing the project's goal of trustworthy scaling-law inference before claiming a missing term is small.

The frozen [plan](PREREG.md) covers 153 margin evaluations on three existing surfaces. This is a numerical audit; it cannot repair Experiment 36's failed statistical coverage gate. [Live results](results.md).

Run from the repository root with the existing Python environment:

```sh
python experiments/37_full_grid_inversion_audit_start_30Dec2026/run_audit.py
```

Live dependency: the paper and report cite this folder and its saved per-margin results; retain the canonical path.
