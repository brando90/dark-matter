"""Unit tests for Experiment 27: global convexity, M_quad nesting, and non-circular disjoint baseline."""
from __future__ import annotations

import numpy as np

from lib27 import (
    WIDTHS,
    eval_q_asym,
    load_disjoint_tuned_baseline,
    load_sweep_and_meta,
    predict_m_asym,
    predict_m_quad,
)


def test_global_convexity_midpoint() -> None:
    rng = np.random.default_rng(20261225)
    for d_lr, d_bs in [(0.3, 0.2), (-0.4, 0.15), (0.25, -0.35), (-0.2, -0.5), (0.0, 0.0)]:
        L11, L21, L22 = 0.22, -0.11, 0.19
        u1, v1 = rng.uniform(-5.0, 5.0, size=10000), rng.uniform(-5.0, 5.0, size=10000)
        u2, v2 = rng.uniform(-5.0, 5.0, size=10000), rng.uniform(-5.0, 5.0, size=10000)
        q1 = eval_q_asym(u1, v1, L11, L21, L22, d_lr, d_bs)
        q2 = eval_q_asym(u2, v2, L11, L21, L22, d_lr, d_bs)
        qm = eval_q_asym(0.5 * (u1 + u2), 0.5 * (v1 + v2), L11, L21, L22, d_lr, d_bs)
        assert np.all(qm <= 0.5 * (q1 + q2) + 1e-12), f"Convexity violated for d_lr={d_lr}, d_bs={d_bs}"
        assert float(eval_q_asym(np.array([0.0]), np.array([0.0]), L11, L21, L22, d_lr, d_bs)[0]) == 0.0
        assert np.all(q1 >= 0.0)


def test_nesting_with_m_quad() -> None:
    T, _, _ = load_sweep_and_meta()
    base_fit = dict(
        E=1.9, A=3.1, alpha=0.22,
        a_lr=-4.0, b_lr=-0.35, a_bs=3.2, b_bs=0.41,
        L11=0.24, L21=-0.08, L22=0.18, delta_b95=0.015,
        count_col="N_nonemb",
    )
    asym_fit = dict(base_fit, d_lr=0.0, d_bs=0.0)
    t_q, b_q, p_q = predict_m_quad(base_fit, T)
    t_a, b_a, p_a = predict_m_asym(asym_fit, T)
    assert np.max(np.abs(t_q - t_a)) < 1e-12
    assert np.max(np.abs(b_q - b_a)) < 1e-12
    assert np.max(np.abs(p_q - p_a)) < 1e-12


def test_noncircular_disjoint_baseline() -> None:
    T, _, _ = load_sweep_and_meta()
    tuned_by_w, sw_ids, ts_ids = load_disjoint_tuned_baseline(T)
    assert len(sw_ids) == 566
    assert len(sw_ids & ts_ids) == 0, f"Overlap between sweep and tuned runs: {sw_ids & ts_ids}"
    for w in WIDTHS:
        assert w in tuned_by_w, f"Missing width {w} in disjoint tuned baseline"
        assert np.isfinite(tuned_by_w[w])


if __name__ == "__main__":
    test_global_convexity_midpoint()
    test_nesting_with_m_quad()
    test_noncircular_disjoint_baseline()
    print("ALL 3 EXP 27 UNIT TESTS PASSED")
