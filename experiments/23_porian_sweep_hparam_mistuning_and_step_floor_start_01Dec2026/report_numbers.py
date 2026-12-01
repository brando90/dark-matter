"""Print every number quoted in results.md from the saved result files (12-01-2026).

    python -P report_numbers.py > results/report_numbers.txt
Each line is `key = value`; check_results_md.py reads these lines and checks results.md against them.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parent / "results"


def f3(x):
    return f"{x:+.3f}"


def main():
    out = []
    put = lambda k, v: out.append(f"{k} = {v}")  # noqa: E731
    g = json.loads((R / "controls_gates.json").read_text())
    tr = json.loads((R / "controls_truth.json").read_text())
    s = json.loads((R / "real_summary.json").read_text())
    ph = json.loads((R / "posthoc_diagnostics.json").read_text())
    env = json.loads((R / "run_environment.json").read_text())
    put("verdict", s["verdict"])
    put("conditional_table_reading", s["conditional_table_reading"])
    put("n_runs", s["n_runs"])
    put("n_seed_runs", s["n_seed_runs"])
    for n, v in g["G1"]["coverage_of_zero"].items():
        put(f"G1_cover_{n}", f"{v}/40")
    for k, v in g["G1"]["median_env_bias"].items():
        put(f"G1_median_bias_{k}", f3(v))
    put("G1_passed", g["G1"]["passed"])
    for n, v in g["G2"]["detected"].items():
        put(f"G2_detected_{n}", f"{v}/40")
    put("G2_tiny_cut", f"{g['G2']['tiny_reduction_ge30']}/40")
    put("G2_large_cut_info", f"{g['G2']['large_reduction_ge30_info']}/40")
    put("G1_tiny_cut_info", f"{g['G1']['tiny_reduction_ge30_info']}/40")
    put("G2_passed", g["G2"]["passed"])
    for n, v in g["G2"]["median_delta"].items():
        put(f"G2_median_delta_{n}", f3(v))
    for k, v in tr["G2_true_delta"].items():
        if k.endswith("|top3"):
            put(f"G2_true_delta_{k.split('|')[0]}", f3(v))
    put("G2_C_step", f"{tr['G2_C_step']:.4f}")
    put("G2_C_lr", f"{tr['G2_C_lr']:.4f}")

    W = pd.read_csv(R / "real_widths.csv")
    for r in W.itertuples():
        w = int(r.width)
        put(f"w{w}_configurations", r.configurations)
        put(f"w{w}_N_nonemb", f"{r.N_nonemb:,.0f}")
        put(f"w{w}_N_tied", f"{r.N_tied:,.0f}")
        put(f"w{w}_N_e5", f"{r.N_e5:,.0f}")
        put(f"w{w}_DN_maxstep", f"{r.DN_tied_maxstep_median:.3f}")
        put(f"w{w}_DN_logged", f"{r.DN_tied_logged_median:.3f}")
        put(f"w{w}_seed_sd", f"{r.seed_sd:.4f}")
        put(f"w{w}_env_top3_raw", f"{r.env_top3_raw:.3f}")
        put(f"w{w}_env_top3_bias", f"{r.env_top3_bias:+.4f}")
        put(f"w{w}_env_top3_corr", f"{r.env_top3_corr:.3f}")
        put(f"w{w}_env_min_raw", f"{r.env_min_raw:.3f}")
        put(f"w{w}_env_min_bias", f"{r.env_min_bias:+.4f}")
        put(f"w{w}_env_min_corr", f"{r.env_min_corr:.3f}")
        put(f"w{w}_best", r.best_configuration)
    D = pd.read_csv(R / "real_delta.csv")
    for r in D.itertuples():
        put(f"delta_{r.variant}_{r.envelope}", f"{f3(r.delta)} [{f3(r.lo)}, {f3(r.hi)}]")
    Gp = pd.read_csv(R / "real_gaps.csv")
    for r in Gp[Gp.envelope == "top3"].itertuples():
        put(f"gap_{r.variant}_w{int(r.width)}", f3(r.gap))
        put(f"L_{r.variant}_w{int(r.width)}", f"{r.L_variant:.3f}")
        if r.variant != "TS":
            put(f"steps_{r.variant}_w{int(r.width)}", f"{r.logged_step:,.0f}")
    M = pd.read_csv(R / "real_marginals_delta.csv")
    for r in M.itertuples():
        put(f"marg_{r.variant}_{r.factor}", f"{f3(r.delta)} [{f3(r.lo)}, {f3(r.hi)}]")
    H = pd.read_csv(R / "real_heldout.csv")
    for r in H.itertuples():
        put(f"heldout_{r.held_out}_{r.count}", f"base {r.rmse_base:.3f}, hparam {r.rmse_hparam:.3f}, "
                                                f"reduction {100 * r.reduction:.1f}%")
        put(f"heldout_{r.held_out}_{r.count}_n", f"{r.n_train} train / {r.n_test} test")
        put(f"heldout_{r.held_out}_{r.count}_train", f"base {r.train_rmse_base:.3f}, hparam {r.train_rmse_hparam:.3f}")
        put(f"heldout_{r.held_out}_{r.count}_p_hparam", r.p_hparam)
    LR = pd.read_csv(R / "real_lrt.csv")
    for r in LR.itertuples():
        put(f"lrt_{r.ladder}_{r.count}", f"T {r.T:.3f}, p {r.p_value:.6f}, detect {r.detect}, B_used {r.B_used}, "
                                         f"collapsed {r.collapsed}")
    d1, d2 = ph["D1_G1_with_w96_sd_set_to_w128"], ph["D2_tiny_heldout_random_starts"]
    for n, v in d1["cover"].items():
        put(f"D1_cover_{n}", f"{v}/40")
    put("D1_bias_w96", f3(d1["median_env_bias_top3"]["w96"]))
    put("D2_best_train", f"{d2['best_train_rmse']:.4f}")
    put("D2_test_range", f"{d2['test_rmse_range_among_those'][0]:.3f} to {d2['test_rmse_range_among_those'][1]:.3f}")
    put("D2_near", f"{d2['starts_within_1e4_of_best']}/60")
    put("D2_no_step_test", f"{d2['no_step_term_test_rmse']:.3f}")
    put("D2_reduction_vs_base", f"{100 * (1 - d2['test_rmse_range_among_those'][0] / d2['base_test_rmse']):.1f}%")
    for w, row in ph["D3_loss_vs_bs_at_lr3e3_b99"].items():
        for bs, v in row.items():
            put(f"D3_w{w}_bs{bs}", f"{v:.4f}")
    ts = pd.read_csv(R / "real_ts.csv")
    for r in ts.itertuples():
        put(f"TS_w{int(r.width)}_setting", f"lr {r.lr:g} and bs {r.bs:.0f}")
    import ast
    for r in H.itertuples():
        ph_ = ast.literal_eval(r.p_hparam)
        put(f"heldout_{r.held_out}_{r.count}_C_step_zeta", f"zeta {ph_[4]:.1f}, C_step {ph_[3]:g}")
    ss = pd.read_csv(R.parent.parent / "dm2_real_ladders" / "results" / "seed_sigma.csv")
    for r in ss[ss.dataset == "rw"].itertuples():
        put(f"seed_tpp_w{int(r.width)}", f"{r.tpp:.0f}")
    for line in (R / "run_log.txt").read_text().splitlines():
        hhmmss = line.split()[1] + " " + line.split()[2]
        if "run_controls.py done" in line:
            put("log_controls_done", hhmmss)
        if "run_real.py start" in line:
            put("log_real_start", hhmmss)
    put("cpu_core_hours", f"{env['total_cpu_core_hours']:.3f}")
    put("cpu_s", f"{env['total_cpu_s']:.1f}")
    put("python", env["python"])
    put("host", env["host"])
    print("\n".join(out))


if __name__ == "__main__":
    main()
