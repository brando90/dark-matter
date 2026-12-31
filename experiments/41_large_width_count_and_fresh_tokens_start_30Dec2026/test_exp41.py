"""Deterministic protocol checks, including missing and corrupted input cases."""
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze41 as a
import design41 as de


def test_design():
    cfgs = [de.spec(d, s) for d in de.DEPTHS for s in range(4)]
    assert len(set(c["k"] for c in cfgs)) == 40
    assert sum(c["body"] > 113_541_120 for c in cfgs) == 16
    for c in cfgs:
        w = c["width"]
        assert c["body"] == c["depth"]*(4*w*w+3*w*(3*w))
        assert c["embeddings"] == 8192*2*w
        assert c["tokens"] == 480*128*c["batch"]
    assert [de.rate(1, j) for j in [1, 40, 160, 401, 480]] == [.025, 1, 1, 1, .0125]


def test_no_reuse_within_fresh():
    for d in (4, 17):
        blocks = de.windows(de.spec(d, 0))
        first = blocks["trunk"]
        for repeat in np.split(blocks["repeat"], 2):
            np.testing.assert_array_equal(np.sort(first), np.sort(repeat))
        all_fresh = np.r_[first, blocks["fresh"]]
        assert np.unique(all_fresh).size == all_fresh.size
        assert all_fresh.max()*128+128 < de.TRAIN


def test_sign_flips_include_ties():
    # With a zero entry each of the remaining patterns occurs twice.
    v = np.array([0., 1., 2., -1.])
    direct = [sum(sign*v) for sign in itertools.product([-1, 1], repeat=len(v))]
    assert a.sign_tail(v)["p"] == np.mean(np.asarray(direct) >= v.sum())
    assert a.sign_tail(np.array([0., 0.]))["p"] == 1
    assert a.freshness(np.zeros((4, 4)))["p"] == 1/65536
    assert a.freshness(np.full((4, 4), .03))["p"] == 1
    with pytest.raises(ValueError):
        a.freshness(np.zeros((4, 3)))


def test_gate_and_multiplicity():
    A = dict(contrast=dict(p=.001), control=dict(p=.05), delta=1.)
    B = dict(p=.0005, width_means=[0.]*4)
    assert a.decisions(A, B)["joint"]
    assert a.decisions(A, B)["holm"] == [.001, .001]
    assert not a.decisions(A, dict(B, p=.00125))["joint"]
    assert not a.decisions(A, dict(B, width_means=[.03, 0, 0, 0]))["joint"]
    assert not a.decisions(dict(A, control=dict(p=.049)), B)["joint"]
    assert not a.decisions(dict(A, delta=0), B)["joint"]
    assert a.decisions(None, B)["holm"] == [1., .001]
    assert a.decisions(None, B)["H41a"] == "unresolved"
    assert a.tail(np.arange(3999), 3995)["p"] == .00125


def test_held_out_cannot_change_training():
    n = np.arange(1., 11.)
    y = 2 + 3*n**(-.3)
    pred = a.predict(n, y[:6])
    np.testing.assert_allclose(pred, y[6:], atol=1e-6)
    y[6:] += 1
    np.testing.assert_allclose(a.forecast(n, n+1, y)["body"]["pred"], pred)
    with pytest.raises(ValueError):
        a.predict(n, y)


def test_incomplete_or_contaminated(tmp_path):
    sanity = (HERE/"raw/sanity_0.json").read_text()
    (tmp_path/"sanity_0.json").write_text(sanity)
    with pytest.raises(ValueError, match="missing or unexpected"):
        a.load(tmp_path)
    row = json.loads(sanity)
    row["shifted"] = False
    (tmp_path/"sanity_0.json").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="sanity"):
        a.load(tmp_path)


def test_only_binomial_inversion_gets_rounding_tolerance():
    result = json.loads((HERE/"out/summary.json").read_text())
    altered = json.loads(json.dumps(result))
    altered["counting"]["control"]["mc_ci95"][1] += 1e-13
    a.verify_summary(altered, result)
    assert altered != result
    altered["counting"]["contrast"]["p"] += 1e-13
    with pytest.raises(ValueError, match="summary differs"):
        a.verify_summary(altered, result)
    altered["counting"]["control"]["mc_ci95"][1] += 1e-7
    with pytest.raises(ValueError, match="interval differs"):
        a.verify_summary(altered, result)
