"""Unit tests for Experiment 24 library."""
from __future__ import annotations

import math
import numpy as np

from lib24 import (
    D_SCALE,
    N_SCALE,
    aggregate_cells,
    fit_body_free_cw,
    fit_joint_m1,
    fit_joint_m2,
    fit_joint_m_av,
    fit_m1_1d,
    fit_m_av_1d,
    load_e5_evals,
    profile_joint_m1,
)


def test_e5_loader_counts():
    rows = load_e5_evals()
    cool_120 = aggregate_cells(rows, kinds=["cool@5", "cool@10", "cool@20"])
    cool_40 = aggregate_cells(rows, kinds=["cool@20"])
    const_160 = aggregate_cells(rows, kinds=["const"], tpps=[2.5, 5.0, 10.0, 20.0])
    assert len(cool_120) == 120
    assert len(cool_40) == 40
    assert len(const_160) == 160


def test_joint_m2_strict_nesting():
    rows = load_e5_evals()
    cool_120 = aggregate_cells(rows, kinds=["cool@5", "cool@10", "cool@20"])
    m1 = fit_joint_m1(cool_120, c=0.03, fast=True)
    m2 = fit_joint_m2(cool_120, c=0.03, m1_fit=m1, fast=True)
    assert m2["rss"] <= m1["rss"] + 1e-12
    assert m2["B"] >= 0.0
    assert m2["A"] >= 0.0
    assert m2["G"] >= 0.0


def test_noiseless_joint_recovery():
    rows = load_e5_evals()
    cool_120 = aggregate_cells(rows, kinds=["cool@5", "cool@10", "cool@20"])
    E_true = {8192: 1.65, 32768: 1.55, 50432: 1.50}
    syn = []
    for cell in cool_120:
        N_eff = (cell["nonemb"] + 0.05 * cell["emb"]) / N_SCALE
        D = cell["D_ref"] / D_SCALE
        c2 = dict(cell)
        c2["y"] = E_true[cell["V"]] + 3.0 * (N_eff ** (-0.25)) + 0.9 * (D ** (-0.30))
        syn.append(c2)
    fit = profile_joint_m1(syn, fast=True)
    assert abs(fit["c"] - 0.05) < 0.005
    assert fit["rmse"] < 1e-4


def test_m_av_beats_m1_c0_in_sample():
    rows = load_e5_evals()
    cool_40 = aggregate_cells(rows, kinds=["cool@20"])
    f0 = fit_m1_1d(cool_40, c=0.0)
    fa = fit_m_av_1d(cool_40)
    assert fa["rss"] <= f0["rss"] + 1e-10


def test_body_free_cw_runs():
    rows = load_e5_evals()
    cool_40 = aggregate_cells(rows, kinds=["cool@20"])
    res = fit_body_free_cw(cool_40)
    assert res["n"] == 40
    assert len(res["delta_v"]) == 10
    assert res["rss_per_width"] <= res["rss_shared"] + 1e-10
    assert res["rss_shared"] <= res["rss_null"] + 1e-10
