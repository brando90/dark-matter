"""Unit tests for Experiment 40."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_exp40 import (  # noqa: E402
    exact_signflip_onesided,
    exact_tost,
    holm_adjusted,
    holm_reject,
    load_arm_ladder,
    n_of,
    observed_T,
)


def test_holm_hand_example():
    p = [0.01, 0.04, 0.03, 0.005]
    assert holm_reject(p) == [True, False, False, True]
    assert holm_adjusted(p) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_holm_strict_boundary():
    # Frozen H40-2 rule is adjusted p < 0.05, not <=.
    p = [0.025, 0.0255]
    adj = holm_adjusted(p)
    assert adj == pytest.approx([0.05, 0.05])
    assert holm_reject(p) == [False, False]
    assert not all(v < 0.05 for v in adj)


def test_exact_signflip_all_positive():
    # n=3, all positive: only the all-plus assignment has mean >= observed mean
    v = np.array([0.2, 0.3, 0.4])
    assert exact_signflip_onesided(v) == pytest.approx(1 / 8)


def test_exact_tost_n3_hand_example():
    d = np.array([-0.01, -0.02, -0.015])
    out = exact_tost(d, margin=0.030)
    # d+0.030 and 0.030-d are all positive, so each one-sided p is 1/8.
    assert out["n_assign"] == 8
    assert out["p_lower"] == pytest.approx(1 / 8)
    assert out["p_upper"] == pytest.approx(1 / 8)
    assert out["p_exact"] == pytest.approx(1 / 8)


def test_delta_T_sign_on_planted_embedding_ladder():
    # Real E5 tied-8k counts; losses follow a one-term body law plus small noise.
    n_body, n_emb, _ = load_arm_ladder("tied_8k", 8192, "tied")
    rng = np.random.default_rng(0)
    loss = 1.8 + 3.0 * (n_body / 1e6) ** (-0.3) + 0.01 * rng.normal(size=len(n_body))
    t0 = observed_T(n_of(n_body, n_emb, 0.0), loss)
    t1 = observed_T(n_of(n_body, n_emb, 1.0), loss)
    assert t1 - t0 > 0.0
