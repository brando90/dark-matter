"""Unit tests for Experiment 39 (parser and multiplicity corrections)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_exp39 import by, extract, holm, holm_adjusted, parse_number  # noqa: E402


def test_parse_number_forms():
    assert parse_number("0.0180") == pytest.approx(0.018)
    assert parse_number("1.21\\times 10^{-4}") == pytest.approx(1.21e-4)
    assert parse_number("1.25 \\times 10^{-18}") == pytest.approx(1.25e-18)
    assert parse_number("7.63\\times10^{-6}") == pytest.approx(7.63e-6)
    assert parse_number("1.21e-4") == pytest.approx(1.21e-4)


def test_extract_classes_and_thresholds():
    line = (r"gain ($p_{\mathrm{Holm}}=0.0020$, raw $p=0.750$, $p_{\mathrm{tol}}=1.000$, "
            r"McNemar $p_{\mathrm{Holm}}=1.21\times 10^{-4}$; reject at $p < 0.05$ and $p\le 0.10$; "
            r"slope $\alpha$, top-$p$ sampling)")
    rep, thr = extract([line])
    got = [(r["subscript_class"], r["value"]) for r in rep]
    assert got == [("holm", pytest.approx(0.0020)), ("raw", pytest.approx(0.750)),
                   ("tol", pytest.approx(1.0)), ("holm", pytest.approx(1.21e-4))]
    assert [t["value"] for t in thr] == [pytest.approx(0.05), pytest.approx(0.10)]


def test_extract_ignores_words_ending_in_p():
    rep, thr = extract([r"warmup=100 steps, \ep=0.3, top=0.2"])
    assert rep == [] and thr == []


def test_holm_hand_example():
    p = [0.01, 0.04, 0.03, 0.005]
    # sorted: 0.005 (<=0.0125 yes), 0.01 (<=0.01667 yes), 0.03 (<=0.025 no) -> stop
    assert holm(p) == [True, False, False, True]
    assert holm_adjusted(p) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_by_hand_example():
    p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205]
    m = len(p)
    cm = sum(1 / k for k in range(1, m + 1))  # 2.7179
    # thresholds k*0.05/(8*cm): 0.0023, 0.0046, ...; only first passes
    assert by(p) == [True] + [False] * (m - 1)
    assert cm == pytest.approx(2.717857, rel=1e-5)


def test_against_statsmodels_if_available():
    mt = pytest.importorskip("statsmodels.stats.multitest")
    import random
    rng = random.Random(0)
    for _ in range(50):
        p = [rng.random() ** 3 for _ in range(rng.randint(2, 30))]
        assert holm(p) == list(mt.multipletests(p, 0.05, "holm")[0])
        assert by(p) == list(mt.multipletests(p, 0.05, "fdr_by")[0])
        assert holm_adjusted(p) == pytest.approx(list(mt.multipletests(p, 0.05, "holm")[1]))


def test_by_against_scipy():
    from scipy.stats import false_discovery_control
    import random
    rng = random.Random(1)
    for _ in range(50):
        p = [rng.random() ** 3 for _ in range(rng.randint(2, 30))]
        adj = false_discovery_control(p, method="by")
        assert by(p) == [bool(a <= 0.05) for a in adj]
