"""Experiment 22 (12-01-2026): every number quoted in results.md, printed from results/ into results/report_numbers.txt.

    python3 report_numbers.py
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE / "results"


def J(name):
    with open(R / name, "r") as fh:
        return json.load(fh)


def rows(name):
    with open(R / name, "r", newline="") as fh:
        return list(csv.DictReader(fh))


def f(x, d=4):
    return "n/a" if x is None or x == "" else f"{float(x):+.{d}f}" if d >= 0 else str(x)


def main():
    env, rep, ctrl = J("run_environment.json"), J("reproduction.json"), J("controls_summary.json")
    c1, c2, c3, c4 = J("check1_summary.json"), J("check2_width.json"), J("check3_budget.json"), J("check4_joint.json")
    ver, est = J("verdict.json"), J("estimator_checks.json")
    t0, ct = rows("t0_all_slices.csv"), rows("c_tie.csv")
    L, k = [], [0]

    def item(s):
        k[0] += 1
        L.append(f"{k[0]}. {s}")

    L.append("## Inputs and reproduction")
    item(f"Inputs: {env['input_result_json_files']} result.json files read-only; manifest SHA-256 {env['input_manifest_sha256']}.")
    item(f"Reproduction of folder 11 const@20 M1 on [0, 3] step 0.01: c {rep['copy_c']:.12f} (analysis.json {rep['ref_c']:.12f}, "
         f"analyze.py {rep['analyze_c']:.12f}), RSS {rep['copy_rss']:.12f} (analysis.json {rep['ref_rss']:.12f}); largest absolute "
         f"difference {max(rep['abs_diff_copy_c'], rep['abs_diff_copy_rss'], rep['abs_diff_analyze_c'], rep['abs_diff_analyze_rss']):.1e}; "
         f"pass at 1e-9: {rep['pass_1e-9']}.")
    L.append("\n## Controls (40 datasets per condition, 300 bootstrap draws each, reject = p <= 0.05)")
    s = ctrl["_settings"]
    design = {"width_const@20": "const@20, 30 points", "width_cool@20": "cool@20, 30 points",
              "budget_cool": "cool@{5,10,20}, 90 points", "budget_const": "const@{2.5,5,10,20}, 120 points, const@2.5 to const@20",
              "joint_fixed_c": "90 cool points, c fixed at 0.016594, planted +0.15 nat at w128"}
    for t in ("width_const@20", "width_cool@20", "budget_cool", "budget_const", "joint_fixed_c"):
        c = ctrl[t]
        item(f"Control {t} ({design[t]}): null rejections {c['null_rejections']} of {c['null_n']} (gate <= {c['gate_null_max']}); "
             f"planted ({c['planted_mode']}) detections {c['planted_detections']} of {c['planted_n']} (gate >= {c['gate_planted_min']}); "
             f"dBIC > 0 in {c['null_dBIC_pos']} of {c['null_n']} null and {c['planted_dBIC_pos']} of {c['planted_n']} planted; "
             f"control {'PASSED' if c['passed'] else 'FAILED'}.")
    item(f"Control settings: B {s['B']}, per-seed sd {s['sd_seed']}, c_const {s['c_const']}, c_w {s['c_width']}, "
         f"budget drift {', '.join(f'{k_}: {v:+.4f}' for k_, v in s['tpp_drift'].items())}, planted gamma {s['plant_gamma']}, "
         f"planted size {s['plant_size']} (C {s['truth']['joint']['plant_C']:.4f}).")
    L.append("\n## Check 1: M1 c profile per slice (30 points, grid [-0.07, 1.5] step 0.005 + refinement, c > -0.081)")
    for nm, v in c1.items():
        sets = " U ".join(f"[{x['lo']:+.4f}, {x['hi']:+.4f}]" for x in v["set"])
        ext = "" if v["set_lo_extended_below_grid"] is None else f"; set extends below the grid to {v['set_lo_extended_below_grid']:+.4f}"
        item(f"Check 1 {nm}: c {v['c']:+.4f}, 95% set {sets}{ext}, alpha {v['alpha']:.4f}, A {v['A']:.4f}, "
             f"E_8k {v['E']['8192']:.4f}, E_32k {v['E']['32768']:.4f}, E_50k {v['E']['50432']:.4f}, RSS {v['rss']:.5f}; "
             f"inside [-0.07, 0.10] {v['inside_box']}, excludes 0.5 and 1.0 {v['excludes_0p5_and_1']}, pass {v['pass_']}.")
    L.append("\n## Check 2: per-width c_w vs shared c (30 points, k 10 vs 6, 500 bootstrap draws)")
    for nm, v in c2.items():
        cw = ", ".join(f"w{w} {x:+.4f}" for w, x in v["alt"]["c_w"].items())
        item(f"Check 2 {v['slice']}: T {v['T']:.3f}, p {v['p']:.4f} ({v['n_boot']} draws), dBIC {v['dBIC']:+.2f}, "
             f"RSS shared {v['rss_null']:.5f}, per-width {v['rss_alt']:.5f}; shared c {v['null']['c']:+.4f} (alpha "
             f"{v['null']['alpha']:.4f}); per-width {cw} (alpha {v['alt']['alpha']:.4f}); bootstrap sd {v['sd_boot']:.5f}.")
    L.append("\n## Check 3: per-budget c_r vs shared c (500 bootstrap draws)")
    for nm, v in c3.items():
        cr = ", ".join(f"{a} {x:+.4f}" for a, x in v["alt"]["c_r"].items())
        item(f"Check 3 {nm} = {'cool@{5,10,20}' if nm == 'budget_cool' else 'const@{2.5,5,10,20}'} ({v['npts']} points, k {v['k_alt']} vs {v['k_null']}): dBIC {v['dBIC']:+.2f}, T {v['T']:.3f}, "
             f"p {v['p']:.4f}, RSS shared {v['rss_null']:.5f}, per-budget {v['rss_alt']:.5f} (sum of check-1 minima "
             f"{v['check1_sum_of_profile_minima']:.5f}); shared c {v['null']['c']:+.4f}; per-budget {cr}.")
    L.append("\n## Check 4: joint M1_joint vs M2_joint on the 90 cool points (500 bootstrap draws)")
    for nm, v in c4.items():
        a, n = v["alt"], v["null"]
        item(f"Check 4 c {v['c_mode']}{' at 0.016594' if v['c_mode'] == 'fixed' else ''}: T {v['T']:.3f}, p {v['p']:.4f}, dBIC {v['dBIC']:+.2f}, RSS M1 {v['rss_null']:.5f}, "
             f"M2 {v['rss_alt']:.5f}; M1: c {n['c']:+.4f}, alpha {n['alpha']:.4f}, beta {n['beta']:.4f}, A {n['A']:.4f}, "
             f"B {n['B']:.4f}, E {', '.join(f'{x:.4f}' for x in n['E'])}; M2: alpha {a['alpha']:.4f}, beta {a['beta']:.4f}, "
             f"gamma {a['gamma']:.4f}, A {a['A']:.4f}, B {a['B']:.4f}, C {a['C']:.4f}, E {', '.join(f'{x:.4f}' for x in a['E'])}, "
             f"fitted fast term mean at w128 {a['fast_term_mean_w128']:.4f} and at w320 {a['fast_term_mean_w320']:.4f}; "
             f"residual sd {v['sd_boot']:.5f}.")
    L.append("\n## T0 = untied - tied (nats), paired by seed; const: 3 pairs and t-interval; cool: seed 0 only")
    for nm in ("const@2.5", "const@5", "const@10", "const@20", "cool@5", "cool@10", "cool@20"):
        for V in ("8192", "32768", "50432"):
            rr = [r for r in t0 if r["slice"] == nm and r["V"] == V]
            parts = [f"w{r['width']} {f(r['T0'])}" + (f" [{f(r['lo'])}, {f(r['hi'])}]" if r["lo"] else "") for r in rr]
            item(f"T0 {nm} V {V}: " + "; ".join(parts) + ".")
    L.append("\n## Tying-only c_tie(vocab, slice) normalized by the tied ladder's local slope (descriptive)")
    for nm in ("const@2.5", "const@5", "const@10", "const@20", "cool@5", "cool@10", "cool@20"):
        rr = [r for r in ct if r["slice"] == nm]
        parts = [f"V {r['V']} {f(r['c_tie'])}" + (f" [{f(r['lo'])}, {f(r['hi'])}] (seeds {r['per_seed']})" if r["lo"] else "")
                 for r in rr]
        item(f"c_tie {nm}: " + "; ".join(parts) + ".")
    rec = {k_: (min(r["c_tie"] for r in v), max(r["c_tie"] for r in v)) for k_, v in est["c_tie"].items()}
    item("c_tie recovery on near-noiseless synthetic data (21 vocab x slice estimates each): " +
         "; ".join(f"true {k_}: {lo:+.4f} to {hi:+.4f}" for k_, (lo, hi) in rec.items()) + ".")
    ck = est["check1"]
    item("Check 1 recovery on one synthetic dataset each: null (c 0.016) c " +
         ", ".join(f"{x['c']:+.4f}" for x in ck["null"].values()) + "; budget drift c " +
         ", ".join(f"{x['c']:+.4f}" for x in ck["budget"].values()) + " (slice order " + ", ".join(ck["null"]) + ").")
    L.append("\n## Verdict and cost")
    chk = ver["checks"]
    item(f"Verdict: {ver['verdict']}. Check 1 {chk['1']['status']} (failing slices: {', '.join(chk['1']['failing_slices']) or 'none'}); "
         f"check 2 {chk['2']['status']} ({', '.join(f'{a}: {b}' for a, b in chk['2']['per_slice'].items())}); "
         f"check 3 {chk['3']['status']}; check 4 {chk['4']['status']}.")
    item(f"Cost: {env['total_cpu_core_hours']:.2f} CPU core-hours in total (controls {env['controls_worker_cpu_s'] / 3600:.2f} "
         f"core-hours of worker CPU, {env['controls_wall_s'] / 60:.1f} min wall; real tests {env['real_worker_cpu_s'] / 3600:.2f} "
         f"core-hours, {env['real_wall_s'] / 60:.1f} min wall), {env['workers']} workers on {env['host']}, Python {env['python']}, "
         f"NumPy {env['numpy']}, SciPy {env['scipy']}.")
    (R / "report_numbers.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
