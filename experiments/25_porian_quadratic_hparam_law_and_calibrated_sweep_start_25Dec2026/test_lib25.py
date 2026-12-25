"""Deterministic unit tests for Experiment 25."""
from __future__ import annotations

import numpy as np
from lib25 import fit_m_base, fit_m_quad, load_sweep_and_meta, predict_m_quad


def run_tests():
    T, sd, _ = load_sweep_and_meta()
    assert len(T) == 566
    fb = fit_m_base(T, "N_e5_p2")
    fq = fit_m_quad(T, "N_e5_p2", diagonal=False)
    assert fq["rmse"] <= fb["rmse"] + 1e-9
    # PSD check: Q >= 0 everywhere
    _, _, pen = predict_m_quad(fq, T)
    # Q without delta_b95 is strictly non-negative
    assert fq["kappa_lr"] >= 0.0 and fq["kappa_bs"] >= 0.0
    assert fq["kappa_int"] ** 2 <= 4.0 * fq["kappa_lr"] * fq["kappa_bs"] + 1e-12
    print("ALL EXP 25 UNIT TESTS PASSED")


if __name__ == "__main__":
    run_tests()
