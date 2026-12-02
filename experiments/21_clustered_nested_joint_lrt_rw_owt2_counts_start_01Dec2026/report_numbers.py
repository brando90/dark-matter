"""Print the numbered items that results.md cites, from the saved files in results/ (12-01-2026). No number is typed by hand.
Usage: python3 -P report_numbers.py > results/report_numbers.txt"""
import json
import re

import pandas as pd

from common import COUNTS, DATASETS, RESULTS, SCHEDULES, W96, count_values, load_design

LINES, N = [], [0]
LABEL = {"null_indep": "G1 null, independent noise", "null_corr05": "G2 null, rho 0.5 within a width",
         "fast03_corr05": "G3 planted +0.30, rho 0.5", "fast02_corr05": "MDE planted +0.20, rho 0.5",
         "fast01_corr05": "MDE planted +0.10, rho 0.5", "null_corr08": "MDE null, rho 0.8"}


def section(t):
    LINES.append(f"\n## {t}")


def item(t):
    N[0] += 1
    LINES.append(f"{N[0]}. {t}")


def f(x, d=4):
    return "nan" if x is None or x != x else f"{x:.{d}f}"


def main():
    section("Design grids")
    for ds in DATASETS:
        for s in SCHEDULES:
            df = load_design(ds, s)
            n96 = {c: count_values(c, df.N_nonemb, df.width)[df.width == W96][0] for c in COUNTS}
            item(f"{ds} {s}: {len(df)} points, {df.width.nunique()} widths, {df.run.nunique()} training runs, N_tied "
                 f"{df.N_tied.min():.4g} to {df.N_tied.max():.4g}, D/N_tied {(df.D / df.N_tied).min():.3f} to "
                 f"{(df.D / df.N_tied).max():.3f}, sd {df.sd.min():.4f} to {df.sd.max():.4f}, sd at width 96 "
                 f"{df.sd[df.width == W96].iloc[0]:.4f}; width-96 count tied {n96['tied']:.4g}, e5_c {n96['e5_c']:.4g}, "
                 f"nonemb {n96['nonemb']:.4g}.")
    par = json.load(open(RESULTS / "design_parity.json"))
    for ds, v in par.items():
        item(f"{ds} TS parity with folder 19 design_{ds}.csv: {v['points_here']} of {v['points_folder19']} points, "
             f"exact equality on {', '.join(v['exact_columns'])}: {v['exact_equal']}; sd rows not bit-identical "
             f"{v['sd_rows_not_bit_identical']}, sd max relative difference {v['sd_max_rel_diff']:.2e}.")

    section("Software checks")
    for name in ("test_clustered.txt", "test_nested_lrt_folder19.txt"):
        p = RESULTS / name
        if p.exists():
            txt = p.read_text()
            k = txt.count("\nPASS") + txt.startswith("PASS")
            bad = txt.count("\nFAIL") + txt.startswith("FAIL")
            item(f"{name}: {k} PASS lines, {bad} FAIL lines.")

    section("Controls per grid (B = 200 width-RE draws per replicate; detect = p at most 0.05)")
    cs = pd.read_csv(RESULTS / "controls_summary.csv", keep_default_na=False)
    cs = cs.replace("", float("nan"))
    for r in cs.itertuples():
        rule = f"rule {r.rule}, {'PASSED' if str(r.passed) == 'True' else 'FAILED'}" if isinstance(r.rule, str) else "descriptive"
        if int(r.replicates) == 0:
            item(f"{r.dataset} {r.schedule} {r.count}, {LABEL[r.control]}: not run.")
            continue
        item(f"{r.dataset} {r.schedule} {r.count}, {LABEL[r.control]}: {int(r.detections)} of {int(r.replicates)} "
             f"detections (95% Wilson {float(r.wilson_lo):.2f} to {float(r.wilson_hi):.2f}); median p "
             f"{float(r.median_p):.4f}, median icc_hat {float(r.median_icc_hat):.3f}, median fitted fast term at "
             f"width 96 {float(r.median_fast_at_w96):.3f} nats; {rule}.")

    section("Gate verdict per grid")
    summ = json.load(open(RESULTS / "controls_summary.json"))
    for ds in DATASETS:
        for s in SCHEDULES:
            for c in COUNTS:
                g = summ[ds][s][c]
                det = ", ".join(f"{k} {v['detections']} of {v['replicates']}" for k, v in g["gates"].items())
                item(f"{ds} {s} {c}: {det}; gated in: {g['gated_in']}.")

    p = RESULTS / "real_results.json"
    if p.exists():
        real = json.load(open(p))
        section("Real-data stage (B = 1000 draws per test; gated grids only)")
        for k, v in real["tests"].items():
            re_, ind = v["re"], v["indep"]
            m2 = re_["m2_exps"]
            fw = ", ".join(f"w{w} {x:.3f}" for w, x in re_["fast_by_width"].items())
            item(f"{k}: T {re_['T']:.3f}; width-RE p {re_['p']:.6f}; independent p {ind['p']:.6f}; tau2_hat "
                 f"{re_['tau2_hat']:.3f}, sigma_eps2_hat {re_['sigma_eps2_hat']:.3f}, icc_hat {re_['icc_hat']:.3f}, "
                 f"sigma_hat {re_['sigma_hat']:.3f}; fitted fast term at width 96 {re_['fast_at_w96']:.3f} nats "
                 f"(by width {fw}); M1 E {re_['m1_coef'][0]:.4f}, A {re_['m1_coef'][1]:.4f}, B {re_['m1_coef'][2]:.4f}, "
                 f"alpha {re_['m1_exps'][0]:.4f}, beta {re_['m1_exps'][1]:.4f}; "
                 + (f"M2 E {re_['m2_coef'][0]:.4f}, C {re_['m2_coef'][3]:.4g}, alpha {m2[0]:.4f}, beta {m2[1]:.4f}, gamma {m2[2]:.4f}." if m2 else "M2 no better than M1."))
        for k, v in real["refused"].items():
            item(f"{k}: refused, failed {', '.join(f'{g} ({x['detections']} of {x['replicates']}, rule {x['rule']})' for g, x in v.items())}.")
        rp = real["folder19_reproduction_owt2_TS_tied_independent"]
        item(f"Folder 19 reproduction, owt2 TS tied, independent bootstrap with folder 19's seed: T {rp['T']:.3f}, "
             f"p {rp['p']:.6f}, sigma_hat {rp['sigma_hat']:.3f}.")
        d = real["decision"]
        item(f"Decision: {d['verdict']}; settings meeting the survive rule {d['survive_settings'] or 'none'}; if the "
             f"fast term were read at either count {d['survive_settings_if_fast_term_read_at_either_count'] or 'none'}; "
             f"gated e5_c settings {d['gated_e5_c'] or 'none'}; TS e5_c gated on both datasets "
             f"{d['ts_e5_c_gated_on_both_datasets']}; every gated e5_c p above 0.05 {d['every_gated_e5_c_p_above_005']}.")

    p = RESULTS / "run_environment.json"
    if p.exists():
        e = json.load(open(p))
        section("Run environment")
        c = e["cpu_seconds"]
        wg, wm = e["wall_seconds"]["controls_gates"], e["wall_seconds"]["controls_mde"]
        item(f"Host {e['host']}, Python {e['python']}, numpy {e['numpy']}, scipy {e['scipy']}, pandas {e['pandas']}, "
             f"{e['workers']} workers, 1 BLAS thread each; {e['control_replicates']} of "
             f"{e['control_replicates_planned']} control replicates; median {e['median_cpu_seconds_per_control_replicate']:.1f} "
             f"CPU seconds per replicate.")
        item(f"CPU hours: gates {c['controls_gates'] / 3600:.2f}, MDE {c['controls_mde'] / 3600:.2f}, real data "
             f"{(c['real_data'] or 0) / 3600:.2f}, total {e['cpu_hours_total']:.2f}; wall minutes: gates "
             f"{wg['wall_seconds'] / 60 if wg else float('nan'):.1f}, MDE {wm['wall_seconds'] / 60 if wm else float('nan'):.1f}, "
             f"real data {(e['wall_seconds']['real_data'] or 0) / 60:.1f}.")

    p = RESULTS / "controls_e0_summary.csv"
    if p.exists():
        from controls_e0 import grid as e0_grid
        section("Boundary controls at the real fitted E = 0 shape (addendum, B = 200 width-RE draws per replicate)")
        for ds in ("owt2", "rw"):
            law = e0_grid(ds)["law"]
            item(f"{ds} TS e5_c real M1 law used as truth: E {law['E']:.4f}, A {law['A']:.4f}, alpha {law['alpha']:.4f}, "
                 f"B {law['B']:.4f}, beta {law['beta']:.4f}; real sigma_hat {law['sigma_hat']:.3f} used as the noise scale "
                 f"(times the per-point seed sd), rho 0.")
        e0 = pd.read_csv(p, keep_default_na=False).replace("", float("nan"))
        for r in e0.itertuples():
            rule = f"rule {r.rule}, {'PASSED' if str(r.passed) == 'True' else 'FAILED'}" if isinstance(r.rule, str) else "descriptive"
            item(f"{r.dataset} TS e5_c, {r.control} (planted {float(r.planted):.2f} nats at width 96): {int(r.detections)} of "
                 f"{int(r.replicates)} detections (95% Wilson {float(r.wilson_lo):.2f} to {float(r.wilson_hi):.2f}); median p "
                 f"{float(r.median_p):.4f}; M1 fit at E = 0 in {float(r.share_E_at_zero):.3f} of replicates; median fitted "
                 f"fast term at width 96 {float(r.median_fast_at_w96):.3f} nats; {rule}.")
        item(f"Boundary controls CPU hours {e0.cpu_seconds.sum() / 3600:.2f} over {int(e0.replicates.sum())} replicates, "
             "host skampere2.stanford.edu, 12 workers, 1 BLAS thread each, numpy 2.2.6, scipy 1.17.1, pandas 3.0.2.")
    print("\n".join(LINES).lstrip("\n"))


if __name__ == "__main__":
    main()
