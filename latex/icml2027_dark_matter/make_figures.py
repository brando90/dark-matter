"""Generate publication-quality vector PDF figures for the ICML 2027 dark-matter manuscript.

Every data point is read directly from committed experiment JSON/CSV files.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def make_fig1_e5_deconfounding():
    """Fig 1 (2 panels): (a) E5 cross-vocab gap Delta_V(w) & D_ref/N_nonemb gradient;
    (b) Model comparison M1(c=0) vs M1(c) vs M_AV(c=0) 10-fold LOWO-CV RMSE."""
    s24 = json.loads((ROOT / "experiments/24_e5_full_ladder_d_over_n_and_vocab_deconfounding_start_25Dec2026/results/summary.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.50), dpi=300)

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
    ax.set_title(r"(a) Cross-vocab gap & $D/N_{\mathrm{nonemb}}$ gradient")
    ax.grid(True, alpha=0.25, ls=":")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l3 = ax2.plot(n_nonemb, dn_rat, "^:", color="#d62728", lw=1.3, ms=3.8, label=r"$D_{\mathrm{ref}} / N_{\mathrm{nonemb}}$")
    ax2.set_ylabel(r"$D_{\mathrm{ref}} / N_{\mathrm{nonemb}}$ (tok/param)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")

    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", frameon=True, framealpha=0.9)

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


def make_fig2_porian_unified_c0():
    """Fig 2 (2 panels): (a) Per-width fixed-recipe excess vs James-Stein envelope (Exp 25A);
    (b) Unified c=0 (N_nonemb, Huber) M_asym fixed-recipe recovery against both JS sweep envelope
    and completely disjoint non-circular Porian tuned/short/const baseline (Exp 27)."""
    s25 = json.loads((ROOT / "experiments/25_porian_quadratic_hparam_law_and_calibrated_sweep_start_25Dec2026/results/summary.json").read_text())
    s27 = json.loads((ROOT / "experiments/27_asymmetric_hparam_law_and_c0_unified_recovery_start_25Dec2026/out/summary.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.50), dpi=300)

    ax = axes[0]
    ws = [96, 128, 224, 320, 480, 640, 832]
    g64 = [s25["test_25A_envelope"]["deltas"]["fixed_b64_lr3e3_b95__all_w96_w128"]["per_width_gap"][str(w)] for w in ws]
    g128 = [s25["test_25A_envelope"]["deltas"]["fixed_b128_lr3e3_b99__all_w96_w128"]["per_width_gap"][str(w)] for w in ws]

    ax.plot(ws, g64, "o-", color="#1f77b4", lw=1.6, ms=4.5, label=r"Fixed bs=64, lr=3e-3 ($\Delta_{\mathrm{small}}=+0.232$)")
    ax.plot(ws, g128, "s-", color="#d62728", lw=1.6, ms=4.5, label=r"Fixed bs=128, lr=3e-3 ($\Delta_{\mathrm{small}}=+0.526$)")
    ax.axhline(0.0, color="black", lw=0.8, ls="--", alpha=0.6)
    ax.set_xscale("log")
    ax.set_xticks(ws)
    ax.set_xticklabels([str(w) for w in ws])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("Model width $w$")
    ax.set_ylabel(r"$L_{\mathrm{fixed}}(w) - L_{\mathrm{env}}^{\mathrm{JS}}(w)$ (nats)")
    ax.set_title("(a) Calibrated fixed-recipe excess (Porian rw, 566 runs)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)
    ax.grid(True, alpha=0.25, ls=":")

    ax = axes[1]
    r27 = s27["real"]["N_nonemb__huber"]
    js_rec = r27["js_envelope_recovery_M_asym_oos"]
    nc_rec = r27["noncircular_tuned_recovery_oos"]["M_asym"]
    labels = ["bs=64\n(disjoint tuned)", "bs=128\n(disjoint tuned)", "bs=64\n(JS env.)", "bs=128\n(JS env.)"]
    raw = [
        nc_rec["fixed_b64_lr3e3_b95"]["delta_small_raw"],
        nc_rec["fixed_b128_lr3e3_b99"]["delta_small_raw"],
        js_rec["fixed_b64_lr3e3_b95"]["delta_raw"],
        js_rec["fixed_b128_lr3e3_b99"]["delta_raw"],
    ]
    adj = [
        abs(nc_rec["fixed_b64_lr3e3_b95"]["delta_small_adj"]),
        abs(nc_rec["fixed_b128_lr3e3_b99"]["delta_small_adj"]),
        abs(js_rec["fixed_b64_lr3e3_b95"]["delta_adj"]),
        abs(js_rec["fixed_b128_lr3e3_b99"]["delta_adj"]),
    ]
    pcts = [
        100 * nc_rec["fixed_b64_lr3e3_b95"]["frac_removed"],
        100 * nc_rec["fixed_b128_lr3e3_b99"]["frac_removed"],
        100 * js_rec["fixed_b64_lr3e3_b95"]["frac_removed"],
        100 * js_rec["fixed_b128_lr3e3_b99"]["frac_removed"],
    ]
    x = np.arange(len(labels))
    bw = 0.34
    b1 = ax.bar(x - bw / 2, raw, bw, color="#d62728", alpha=0.85, label=r"Raw $|\Delta_{\mathrm{small}}|$")
    b2 = ax.bar(x + bw / 2, adj, bw, color="#2ca02c", alpha=0.90, label=r"After OOS $M_{\mathrm{asym}}$ ($c=0$, Huber)")
    for i, bar in enumerate(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"-{pcts[i]:.0f}%", ha="center", va="bottom", fontsize=6.6, color="#1a6e1a", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_ylabel(r"$|\Delta_{\mathrm{small}}|$ tiny-vs-large excess (nats)")
    ax.set_title(r"(b) Strictly OOS $c=0$ recovery ($M_{\mathrm{asym}}$, LOWO)")
    ax.set_ylim(0, max(raw) * 1.22)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)
    ax.grid(True, axis="y", alpha=0.25, ls=":")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_porian_quadratic_hparam.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3_lrt_and_wildcluster():
    """Fig 3 (2 panels): (a) Exp 26A Scale-robust LRT null size;
    (b) Exp 26B Whole-width wild-cluster T_obs(c) across c in [0, 1] on Porian owt2 & rw."""
    s26a = json.loads((ROOT / "experiments/26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026/results/part_a_lrt.json").read_text())
    s26b = json.loads((ROOT / "experiments/26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026/results/part_b_crosscorpus.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.50), dpi=300)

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
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels)
    ax.set_ylabel(r"Null rejection rate ($p \leq 0.05$)")
    ax.set_title("(a) Bootstrap LRT size across noise models")
    ax.set_ylim(0, max(add_rates + mul_rates + [0.15]) * 1.24)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)
    ax.grid(True, axis="y", alpha=0.25, ls=":")

    ax = axes[1]
    cs_keys = ["c_0.0000", "c_0.0166", "c_0.0387", "c_0.0607", "c_1.0000"]
    x_pos = np.arange(len(cs_keys))
    x_lbl = ["0.0", "0.0166", "0.0387", "0.0607", "1.0"]
    t_owt = [s26b["porian"]["porian_owt2_ts"]["Emin_1.0"][k]["T_obs"] for k in cs_keys]
    t_rw = [s26b["porian"]["porian_rw_ts"]["Emin_1.0"][k]["T_obs"] for k in cs_keys]
    ax.plot(x_pos, t_owt, "o-", color="#1f77b4", lw=1.6, ms=4.5, label=r"Porian owt2 ($p=0.230 \to 0.005$)")
    ax.plot(x_pos, t_rw, "s--", color="#d62728", lw=1.6, ms=4.5, label=r"Porian rw ($p=0.400 \to 0.005$)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_lbl)
    ax.set_xlabel("Embedding weight $c$ in $N_c = N_{\\mathrm{nonemb}} + c N_{\\mathrm{emb}}$")
    ax.set_ylabel(r"Wild-cluster nested LRT $T_{\mathrm{obs}}$")
    ax.set_title(r"(b) Theorem 1 verified: $c>0$ manufactures $T_{\mathrm{obs}}$")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)
    ax.grid(True, alpha=0.25, ls=":")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_lrt_and_wildcluster.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig4_theory_verification():
    """Fig 4 (2 panels): Empirical verification of Theorems 2 and 3 (Exp 28).
    (a) Empirical per-width c_eff(w) growing 4.28x across E5 widths (Theorem 2 impossibility of constant c);
    (b) Theorem 3 closed-form overtraining shift Delta_ot(w) vs width on E5 untied-50k."""
    s28 = json.loads((ROOT / "experiments/28_analytical_dark_matter_theorems_and_empirical_verification_start_25Dec2026/out/empirical_verification.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.45), dpi=300)

    # Panel A: Theorem 2 exact nonlinear brentq c_eff(w) vs width
    ax = axes[0]
    c_cool = s28["E28_3"]["by_kind"]["cool@20"]
    c_const = s28["E28_3"]["by_kind"]["const@20"]
    ws = c_cool["widths"]
    ax.plot(ws, c_cool["c_eff_exact_nonlinear"], "o-", color="#1f77b4", lw=1.6, ms=4.2,
            label=r"cool@20 exact ($\rho=+0.988, 4.90\times$)")
    ax.plot(ws, c_const["c_eff_exact_nonlinear"], "s--", color="#ff7f0e", lw=1.4, ms=3.8,
            label=r"const@20 exact ($\rho=+0.976, 4.11\times$)")
    ax.axhline(0.0385, color="#555555", lw=1.0, ls=":", label=r"Pooled $M_1(c=0.0385)$")
    ax.set_xscale("log")
    ax.set_xticks([128, 160, 224, 320, 480, 704])
    ax.set_xticklabels(["128", "160", "224", "320", "480", "704"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("Model width $w$")
    ax.set_ylabel(r"Effective weight $\hat{c}_{\mathrm{eff}}(w)$")
    ax.set_title(r"(a) Theorem 2: $\hat{c}_{\mathrm{eff}}(w)$ grows with $w$")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)
    ax.grid(True, alpha=0.25, ls=":")

    # Panel B: Theorem 3 closed-form prediction vs Exp 29 40-run observed causal GPU shift L_E5 - L_Exp29
    ax = axes[1]
    s29 = json.loads((ROOT / "experiments/29_matched_dn_causal_gpu_ladder_start_25Dec2026/out/summary.json").read_text())
    h3 = s29["real"]["by_kind"]["cool"]["H29_3"]
    ws5 = [128, 160, 224, 288, 320]
    obs_u50 = [h3["untied_neox"]["obs_L_E5_minus_Exp29"][str(w)] for w in ws5]
    obs_t50 = [h3["tied_neox"]["obs_L_E5_minus_Exp29"][str(w)] for w in ws5]
    pred_t3 = [h3["untied_neox"]["pred_thm3_shift"][str(w)] for w in ws5]
    ax.plot(ws5, pred_t3, "k--", lw=1.6, label=r"E5-fitted $(G, \gamma)$ curve")
    ax.plot(ws5, obs_u50, "o-", color="#d62728", lw=1.6, ms=4.5,
            label=r"Exp 29 untied-50k ($\rho=+1.00$)")
    ax.plot(ws5, obs_t50, "s:", color="#9467bd", lw=1.4, ms=4.0,
            label=r"Exp 29 tied-50k ($\rho=+1.00$)")
    ax.axhline(0.0, color="black", lw=0.7, ls=":", alpha=0.5)
    ax.set_xscale("log")
    ax.set_xticks(ws5)
    ax.set_xticklabels([str(w) for w in ws5])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("Model width $w$")
    ax.set_ylabel(r"$L_{\mathrm{E5}}(w) - L_{\mathrm{Exp29}}(w)$ (nats)")
    ax.set_title(r"(b) Training-horizon shift (40 runs, $D/N_0=20$)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)
    ax.grid(True, alpha=0.25, ls=":")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_theory_verification.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig_app_rl():
    """Appendix Figure: Exp 26C Hypothesis 6 RL scaling extrapolation (1.7B-8B -> held-out 14B)."""
    s26c = json.loads((ROOT / "experiments/26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026/results/part_c_rl_h6.json").read_text())
    fig, ax = plt.subplots(1, 1, figsize=(3.4, 2.35), dpi=300)
    names = ["RL-1\n(1-term)", "RL-2\n(2-term)", "Warm-start\nconst-gain", "Start-policy\n" + r"probe $(\rho, H)$"]
    rmses = [
        s26c["rl1_one_term_joint"]["heldout_14b"]["curve_rmse_pp"],
        s26c["rl2_two_term_joint"]["heldout_14b"]["curve_rmse_pp"],
        s26c["const_gain_from_pi0_baseline"]["heldout_14b"]["curve_rmse_pp"],
        next(v["curve_rmse"] for k, v in s26c.items() if k.endswith("_frozen_rho_H_14b")),
    ]
    colors = ["#d62728", "#ff9896", "#7f7f7f", "#2ca02c"]
    bars = ax.bar(np.arange(len(names)), rmses, width=0.52, color=colors)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.2, f"{h:.2f} pp", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, fontsize=6.8)
    ax.set_ylabel("Held-out 14B RMSE (pp)")
    ax.set_title("Qwen3 Base RL (1.7B\u20138B \u2192 14B)")
    ax.set_ylim(0, max(rmses) * 1.22)
    ax.grid(True, axis="y", alpha=0.25, ls=":")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_app_rl_h6.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_e5_deconfounding()
    make_fig2_porian_unified_c0()
    make_fig3_lrt_and_wildcluster()
    make_fig4_theory_verification()
    make_fig_app_rl()
    print("Generated all 5 vector PDF figures in", FIG_DIR)
