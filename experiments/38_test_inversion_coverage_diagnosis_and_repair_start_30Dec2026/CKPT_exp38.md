# Experiment 38 Checkpoint — 12-30-2026

Created: 12-30-2026 13:44 CST
Last updated: 12-30-2026 14:09 CST

## Goal
Diagnose the exact mechanism of Experiment 36A's profile-LRT test-inversion undercoverage (`86.5%–89.0%`) and test whether restricted-null wild-cluster resampling with Webb 6-point weights (`Restricted-Webb-WC`) satisfies the pre-registered universal coverage and power gate (`H38-2`).

## What ran
- Committed and pushed frozen `PREREG.md` at `78efc4b` prior to writing or running `run_exp38.py`.
- Verified KKT interior fast-path parity (`max_diff = 3.54e-16`) against unmodified `run_exp32.py`.
- Completed `200/200` `DGP-35` 4-arm replicates, `200/200` `DGP-Porian` 4-arm coverage + power replicates, and `306/306` real-surface full-grid evaluations locally on 8 CPU workers (`$0.00` spend, zero GPUs).
- Passed `pytest test_exp38.py` (`3/3` PASS).

## Results
- `H38-1` CONFIRMED ($p_{\mathrm{Holm}} = 1.25\times 10^{-18}$): unrestricted fitting shrinks smallest-width RMS residuals in `80.5%` (`177/220`) of active draws (median ratio `0.726` / `0.753`); optimizer asymmetry (`Arm 1`) explains `0%` of undercoverage.
- `H38-3` CONFIRMED (McNemar $p_{\mathrm{Holm}} = 1.21\times 10^{-4}$): `Restricted-Webb-WC` reduces false rejections across `400` surfaces from `10.75%` (`43/400`) to `6.25%` (`25/400`), restoring `96.0%` (`8/200`) coverage on $G=16$ `DGP-Porian` (`rw` `0.06`, `owt2` `0.10`, Chinchilla `0.01` nats, all monotone).
- `H38-2` NOT_CONFIRMED: at $G=8, \Delta_0=0.05$ (`DGP-35`), coverage is `90.0%` (`20/200 > 17/200`), `DGP-Porian` $\Delta_0=0.15$ power drops to `72.0%` (`< 80.0%`) due to $H_1$ restricted-residual misspecification inflation, and low-$G$ surfaces (`striped_hyena_26`, `exp35_joint_means`) exhibit large-margin non-monotonicity. Locked reporting rule enforced: bounds remain descriptive diagnostics.

## Stuck / blocked
Nothing. Ready for manuscript/report integration and opposite-family `personal-codex` Light QA.
