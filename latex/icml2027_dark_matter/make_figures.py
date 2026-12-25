"""Generate publication-quality vector PDF figures for the ICML 2027 dark-matter manuscript.

Every data point is read directly from committed experiment JSON/CSV files.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def make_fig1_e5_deconfounding():
    """Fig 1 (2 panels): (A) E5 cross-vocab gap Delta_V(w) decaying monotonically across 10 widths (w128..w704)
    and D_ref/N_nonemb gradient; (B) Model comparison M1(c) vs M1(c=0) vs M_AV(c=0) LOWO-CV RMSE & single-arm LRT."""
    s24 = json.loads((ROOT / "experiments/24_e5_full_ladder_d_over_n_and_vocab_deconfounding_start_25Dec2026/results/summary.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.55), dpi=300)

    # Panel A: Delta_V(w) across all 10 widths (const@20 & cool@20) + twin axis D_ref / N_nonemb
    ws = [128, 160, 224, 288, 320, 384, 480, 576, 640, 704]
    n_nonemb = [s24["dn_summary"][str(w)]["N_nonemb"] / 1e6 for w in ws]
    dv_const = [s24["test_24C"]["bodyfree_const_40"]["delta_v"][str(w)] for w in ws]
    dv_cool = [s24["test_24C"]["bodyfree_cool_40"]["delta_v"][str(w)] for w in ws]
    dn_rat = [s24["dn_summary"][str(w)]["D_ref_over_N_nonemb"] for w in ws]

    ax = axes[0]
    l1 = ax.plot(n_nonemb, dv_const, "o-", color="#1f77b4", lw=1.6, ms=4, label=r"$\Delta_V(w)$ const@20 ($\rho=-1.00$)")
    l2 = ax.plot(n_nonemb, dv_cool, "s--", color="#2ca02c", lw=1.4, ms=3.8, label=r"$\Delta_V(w)$ cool@20 ($\rho=-0.98$)")
    ax.set_xscale("log")
    ax.set_xlabel(r"Non-embedding parameters $N_{\mathrm{nonemb}}$ (millions)")
    ax.set_ylabel(r"$L(\mathrm{8k}) - L(\mathrm{50k})$ (nats)", color="#1f77b4")
    ax.set_title("(a) Cross-vocab gap & $D/N_{\\mathrm{nonemb}}$ gradient")
    ax.grid(True, alpha=0.25, ls=":")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l3 = ax2.plot(n_nonemb, dn_rat, "^:", color="#d62728", lw=1.3, ms=3.8, label=r"$D_{\mathrm{ref}} / N_{\mathrm{nonemb}}$")
    ax2.set_ylabel(r"$D_{\mathrm{ref}} / N_{\mathrm{nonemb}}$ (tokens/param)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")

    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", frameon=True, framealpha=0.9)

    # Panel B: 10-fold LOWO-CV RMSE comparison (M1(c=0), M1(c), M_AV(c=0)) across cool@20, const@20, cool-120 joint
    ax = axes[1]
    groups = ["cool@20\n(n=40)", "const@20\n(n=40)", "cool joint\n(n=120)"]
    m1_c0 = [
        s24["test_24C"]["cool_40"]["lowo"]["lowo_rmse_m1_c0"],
        s24["test_24C"]["const_40"]["lowo"]["lowo_rmse_m1_c0"],
        s24["test_24C"]["cool_120_joint"]["lowo"]["lowo_rmse_joint_m1_c0"],
    ]
    m1_c = [
        s24["test_24C"]["cool_40"]["lowo"]["lowo_rmse_m1_c"],
        s24["test_24C"]["const_40"]["lowo"]["lowo_rmse_m1_c"],
        s24["test_24C"]["cool_120_joint"]["lowo"]["lowo_rmse_joint_m1_c"],
    ]
    mav_c0 = [
        s24["test_24C"]["cool_40"]["lowo"]["lowo_rmse_m_av_c0"],
        s24["test_24C"]["const_40"]["lowo"]["lowo_rmse_m_av_c0"],
        s24["test_24C"]["cool_120_joint"]["lowo"]["lowo_rmse_joint_m_av_c0"],
    ]
    x = np.arange(len(groups))
    w = 0.25
    b1 = ax.bar(x - w, m1_c0, w, color="#999999", label=r"$M_1(c=0)$")
    b2 = ax.bar(x, m1_c, w, color="#ff7f0e", label=r"$M_1(c\ \mathrm{free})$")
    b3 = ax.bar(x + w, mav_c0, w, color="#1f77b4", label=r"$M_{A_V}(c=0)$")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.001, f"{h:.3f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("10-fold LOWO-CV RMSE (nats)")
    ax.set_title(r"(b) $M_{A_V}(c=0)$ beats $M_1(c)$ ($\Delta\mathrm{BIC}=+18.5$ to $+33.5$)")
    ax.set_ylim(0, max(m1_c0) * 1.22)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)
    ax.grid(True, axis="y", alpha=0.25, ls=":")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_e5_deconfounding.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2_porian_quadratic():
    """Fig 2 (2 panels): (A) Calibrated per-width gap of fixed recipes vs James-Stein top-6 envelope;
    (B) Out-of-sample RMSE (M_base vs Exp 23 M_hparam vs Exp 25 M_quad_full) & fixed-recipe recovery."""
    s25 = json.loads((ROOT / "experiments/25_porian_quadratic_hparam_law_and_calibrated_sweep_start_25Dec2026/results/summary.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.55), dpi=300)

    # Panel A: Per-width excess above calibrated James-Stein top-6 envelope
    ax = axes[0]
    ws = [96, 128, 224, 320, 480, 640, 832]
    g64 = [s25["test_25A_envelope"]["deltas"]["fixed_b64_lr3e3_b95__all_w96_w128"]["per_width_gap"][str(w)] for w in ws]
    g128 = [s25["test_25A_envelope"]["deltas"]["fixed_b128_lr3e3_b99__all_w96_w128"]["per_width_gap"][str(w)] for w in ws]

    ax.plot(ws, g64, "o-", color="#1f77b4", lw=1.6, ms=4.5, label=r"Fixed bs=64, lr=3e-3 ($\Delta_{\mathrm{small}}=+0.232$)")
    ax.plot(ws, g128, "s-", color="#d62728", lw=1.6, ms=4.5, label=r"Fixed bs=128, lr=3e-3 ($\Delta_{\mathrm{small}}=+0.525$)")
    ax.axhline(0.0, color="black", lw=0.8, ls="--", alpha=0.6)
    ax.set_xscale("log")
    ax.set_xticks(ws)
    ax.set_xticklabels([str(w) for w in ws])
    ax.set_xlabel("Model width $w$")
    ax.set_ylabel(r"$L_{\mathrm{fixed}}(w) - L_{\mathrm{env}}^{\mathrm{JS}}(w)$ (nats)")
    ax.set_title("(a) Calibrated fixed-recipe excess (Porian rw, 566 runs)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)
    ax.grid(True, alpha=0.25, ls=":")

    # Panel B: Out-of-sample fixed-recipe tiny-end excess before vs after M_quad_full subtraction (N_e5_p2)
    ax = axes[1]
    rec = s25["test_25B_fixed_recipe_recovery"]["N_e5_p2"]
    labels = ["bs=64, lr=3e-3\n(w96, w128)", "bs=128, lr=3e-3\n(w96, w128)"]
    raw = [rec["fixed_b64_lr3e3_b95"]["raw_mean_excess"], rec["fixed_b128_lr3e3_b99"]["raw_mean_excess"]]
    corr = [rec["fixed_b64_lr3e3_b95"]["corrected_mean_excess"], rec["fixed_b128_lr3e3_b99"]["corrected_mean_excess"]]
    x = np.arange(len(labels))
    bw = 0.30
    b1 = ax.bar(x - bw / 2, raw, bw, color="#d62728", alpha=0.85, label="Raw tiny-end excess")
    b2 = ax.bar(x + bw / 2, corr, bw, color="#2ca02c", alpha=0.9, label=r"After $M_{\mathrm{quad}}$ subtraction")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0)
    ax.annotate("97.1% removed", xy=(0 + bw / 2, corr[0] + 0.025), xytext=(0.05, 0.22),
                arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=7.2, ha="center")
    ax.annotate("66.1% removed", xy=(1 + bw / 2, corr[1] + 0.025), xytext=(0.95, 0.26),
                arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=7.2, ha="center")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean held-out tiny-end excess (nats)")
    ax.set_title(r"(b) Out-of-sample recovery ($M_{\mathrm{quad}}$, $N_{\mathrm{e5,p2}}$)")
    ax.set_ylim(0, max(raw) * 1.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)
    ax.grid(True, axis="y", alpha=0.25, ls=":")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_porian_quadratic_hparam.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3_lrt_and_rl():
    """Fig 3 (2 panels): (A) Exp 26A Scale-robust LRT null calibration (additive vs multiplicative noise);
    (B) Exp 26C Hypothesis 6 RL scaling extrapolation (1.7B-8B -> held-out 14B vs Anarres (rho, H))."""
    p_a = ROOT / "experiments/26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026/results/part_a_lrt.json"
    p_c = ROOT / "experiments/26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026/results/part_c_rl_h6.json"
    s26a = json.loads(p_a.read_text())
    s26c = json.loads(p_c.read_text())

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.55), dpi=300)

    # Panel A: Null rejection rates (pooled 600 additive vs 600 multiplicative)
    ax = axes[0]
    modes = ["additive", "log_param", "wild_normal"]
    m_labels = ["Additive\n(DM-1b)", "Log-param\nbootstrap", "Wild-normal\nbootstrap"]
    add_rates = [s26a["modes"][m]["additive_pooled"]["rate"] for m in modes]
    mul_rates = [s26a["modes"][m]["multiplicative_pooled"]["rate"] for m in modes]
    x = np.arange(len(modes))
    bw = 0.32
    b1 = ax.bar(x - bw / 2, add_rates, bw, color="#1f77b4", label="Additive null (600 ladders)")
    b2 = ax.bar(x + bw / 2, mul_rates, bw, color="#ff7f0e", label="Multiplicative null (600 ladders)")
    ax.axhline(0.05, color="black", lw=1.0, ls="--", label="Nominal 0.05 level")
    ax.axhspan(0.025, 0.075, color="gray", alpha=0.12)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels)
    ax.set_ylabel("Null rejection rate ($p \\leq 0.05$)")
    ax.set_title("(a) Bootstrap LRT size across noise models")
    ax.set_ylim(0, max(add_rates + mul_rates + [0.15]) * 1.22)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)
    ax.grid(True, axis="y", alpha=0.25, ls=":")

    # Panel B: Held-out 14B RL extrapolation RMSE (pp)
    ax = axes[1]
    names = ["RL-1\n(1-term N+step)", "RL-2\n(2-term N+step)", "Warm-start\nconst-gain", r"Anarres $(\rho, H)$" + "\n(prospective)"]
    rmses = [
        s26c["rl1_one_term_joint"]["heldout_14b"]["curve_rmse_pp"],
        s26c["rl2_two_term_joint"]["heldout_14b"]["curve_rmse_pp"],
        s26c["const_gain_from_pi0_baseline"]["heldout_14b"]["curve_rmse_pp"],
        s26c["anarres_frozen_rho_H_14b"]["curve_rmse"],
    ]
    colors = ["#d62728", "#ff9896", "#7f7f7f", "#2ca02c"]
    bars = ax.bar(np.arange(len(names)), rmses, width=0.52, color=colors)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.2, f"{h:.2f} pp", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, fontsize=7.2)
    ax.set_ylabel("Held-out 14B RMSE (percentage points)")
    ax.set_title("(b) Hypothesis 6: Qwen3 Base RL (1.7B--8B $\\to$ 14B)")
    ax.set_ylim(0, max(rmses) * 1.22)
    ax.grid(True, axis="y", alpha=0.25, ls=":")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_lrt_and_rl_h6.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_e5_deconfounding()
    make_fig2_porian_quadratic()
    make_fig3_lrt_and_rl()
    print("Generated all 3 vector PDF figures in", FIG_DIR)
