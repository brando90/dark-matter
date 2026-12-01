#!/usr/bin/env python3
"""Print the numbered items that results.md cites, from the saved files in results/ (12-01-2026).

    python3 -P report_numbers.py > results/report_numbers.txt

No number is typed by hand. Nats are printed to 4 decimals; signed differences carry an explicit sign.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -P drops the script directory; e20lib is imported below
R = Path(__file__).resolve().parent / "results"
LINES, N = [], [0]
MAIN = ("e5_c", "nonemb", "tied", "untied", "tied_drop2")
PORIAN = ("porian_rw_bc", "porian_owt2_bc", "porian_rw_ts", "porian_owt2_ts")
ALLC = PORIAN + ("chinchilla_clean234", "porian_rw_bc99", "porian_owt2_bc99")


def section(t):
    LINES.append(f"\n## {t}")


def item(t):
    N[0] += 1
    LINES.append(f"{N[0]}. {t}")


def f4(x):
    return f"{x:.4f}"


def s4(x):
    return f"{x:+.4f}"


gate = json.loads((R / "gate.json").read_text())
ph = json.loads((R / "posthoc_g3.json").read_text())
ver = json.loads((R / "verdict.json").read_text())
env = json.loads((R / "run_environment.json").read_text())
lt = pd.read_csv(R / "largest_third.csv").set_index(["cloud", "variant"])
bins = pd.read_csv(R / "rolling_bins.csv")
rev = pd.read_csv(R / "reverse_residual.csv")
full = pd.read_csv(R / "full_fits.csv").set_index(["cloud", "variant"])
truths = pd.read_csv(R / "control_truths.csv")
ctl = pd.read_csv(R / "controls.csv")
test_txt = (R / "test_e20lib.txt").read_text()

section("Run and software checks")
item(f"test_e20lib.py: {sum(l.startswith('PASS') for l in test_txt.splitlines())} PASS, "
     f"{sum(l.startswith('FAIL') for l in test_txt.splitlines())} FAIL; last line '{test_txt.strip().splitlines()[-1]}'")
for l in test_txt.splitlines():
    if "equals folder 19 design" in l:
        item(f"TS cloud vs folder 19 design file: {l}")
pl = lt.reset_index()
sizes = {c: (int(pl[(pl.cloud == c) & (pl.variant == 'tied')].n_held_sizes.iloc[0]),
             int(pl[(pl.cloud == c) & (pl.variant == 'tied')].n_held_points.iloc[0])) for c in ALLC}
item("Largest-third held-out sizes / points: " + "; ".join(f"{c} {a} sizes, {b} points" for c, (a, b) in sizes.items())
     + ". Training sizes: Porian 10 of 16 widths, Chinchilla 28 of 43 architectures.")
c, r = env["common"], env
item(f"Host {c['host']}; Python {c['python']}, numpy {c['numpy']}, scipy {c['scipy']}, pandas {c['pandas']}; "
     f"BLAS threads {c['blas_threads']}; workers {r['controls']['workers']}")
tot = 0.0
for st in ("controls", "real_fits", "posthoc_g3", "posthoc_bc_tpp5"):
    if st in r:
        tot += r[st]["cpu_seconds"]
        item(f"Stage {st}: UTC {r[st]['utc_start']} to {r[st]['utc_end']}, wall {r[st]['wall_seconds']:.1f} s, "
             f"CPU {r[st]['cpu_seconds']:.1f} s, fits {r[st]['fits']}")
item(f"Total CPU {tot:.1f} s = {tot / 3600:.3f} CPU-core-hours (budget 0.4)")

section("Control gate (20 replicates per truth per grid)")
for g in PORIAN:
    x = gate["per_grid"][g]
    item(f"{g}: G1 e5_c beats tied {x['G1_e5_beats_tied']}/20 ({'pass' if x['G1_pass'] else 'FAIL'}); "
         f"G2 median RMSE(e5_c) - RMSE(tied_drop2) {s4(x['G2_median_e5_minus_drop2'])} ({'pass' if x['G2_pass'] else 'FAIL'}); "
         f"G3 false wins {x['G3_false_wins']}/20 ({'pass' if x['G3_pass'] else 'FAIL'}); "
         f"median e5_c - tied on e5_c truth {s4(x['median_e5_minus_tied_on_e5_truth'])}, on tied truth "
         f"{s4(x['median_e5_minus_tied_on_tied_truth'])}; grid {'PASS' if x['grid_pass'] else 'FAIL'}")
item(f"Gate overall: {'PASS' if gate['gate_pass'] else 'FAIL'} (grids passing "
     f"{sum(v['grid_pass'] for v in gate['per_grid'].values())} of 4)")
for g in PORIAN:
    t = truths[truths.grid == g].set_index("truth")
    item(f"{g} planted truths (in-sample fits): e5_c alpha {t.loc['e5_c','alpha']:.4f}, beta {t.loc['e5_c','beta']:.4f}, "
         f"rmse_in {t.loc['e5_c','rmse_in']:.4f}; tied alpha {t.loc['tied','alpha']:.4f}, beta {t.loc['tied','beta']:.4f}, "
         f"rmse_in {t.loc['tied','rmse_in']:.4f}")
section("Post hoc G3 rerun (200 fresh replicates, planted tied truth; not preregistered)")
for g in PORIAN:
    x = ph[g]
    item(f"{g}: false wins {x['false_wins']}/{x['replicates']} = {x['rate']:.3f}")

section("Largest-third size holdout, pooled RMSE in nats [1,000-draw 95% interval over held-out sizes]")
for cl in ALLC:
    vs = [v for v in lt.loc[cl].index if "-minus-" not in v]
    item(f"{cl} RMSE: " + "; ".join(f"{v} {f4(lt.loc[(cl, v), 'rmse'])} [{f4(lt.loc[(cl, v), 'rmse_lo'])}, "
                                   f"{f4(lt.loc[(cl, v), 'rmse_hi'])}]" for v in vs))
    item(f"{cl} macro-RMSE: " + "; ".join(f"{v} {f4(lt.loc[(cl, v), 'macro_rmse'])}" for v in vs))
    ds = [v for v in lt.loc[cl].index if v.startswith(("e5_c-", "e5_c_", "nonemb-", "untied-", "tied_drop2-"))
          and "-minus-" in v]
    item(f"{cl} differences: " + "; ".join(f"{v} {s4(lt.loc[(cl, v), 'rmse'])} [{s4(lt.loc[(cl, v), 'rmse_lo'])}, "
                                         f"{s4(lt.loc[(cl, v), 'rmse_hi'])}]" for v in ds))

section("Pass/fail rule")
item("Condition 1, RMSE(tied) - RMSE(e5_c) per Porian cloud: " +
     "; ".join(f"{k} {s4(v)}" for k, v in ver["c1_improvement_tied_minus_e5"].items()) +
     f"; e5_c lower on {ver['c1_wins']}/4; median {s4(ver['c1_median'])} (needs 4/4 and >= 0.005); "
     f"holds {ver['c1_holds']}")
item("Condition 2, RMSE(e5_c) - RMSE(tied_drop2) per Porian cloud: " +
     "; ".join(f"{k} {s4(v)}" for k, v in ver["c2_gap_e5_minus_drop2"].items()) +
     f"; median {s4(ver['c2_median'])} (needs <= +0.005); holds {ver['c2_holds']}")
item(f"Condition 3, chinchilla_clean234 RMSE(e5_c) - RMSE(tied) {s4(ver['c3_chin_e5_minus_tied'])} (needs <= +0.002); "
     f"holds {ver['c3_holds']}")
item(f"Rule outcome (descriptive, gate failed): {ver['rule_outcome_descriptive']}; final verdict: {ver['final_verdict']}")

section("Rolling-origin backtests: median entry RMSE (nats) per ratio bin; gains = RMSE(tied) - RMSE(e5_c)")
for cl in ALLC:
    b = bins[bins.cloud == cl]
    parts = []
    for bn in ("1-3x", "3-10x", ">=10x"):
        x = b[b.bin == bn].set_index("variant")
        g = x.loc["gain_tied_minus_e5_c"]
        d = x.loc["e5_c_minus_tied_drop2"]
        parts.append(f"{bn}: entries {int(x.loc['tied','entries'])} (tied_drop2 {int(x.loc['tied_drop2','entries'])}); "
                     + ", ".join(f"{v} {f4(x.loc[v, 'median_rmse'])}" for v in MAIN)
                     + f"; median gain {s4(g.median_rmse)} wins {int(g.wins)} losses {int(g.losses)}"
                     + f"; median e5_c - tied_drop2 {s4(d.median_rmse)} (e5_c better {int(d.wins)}, worse {int(d.losses)})")
    item(f"{cl} | " + " | ".join(parts))

section("Small-end reverse residual (observed - predicted, nats), fit on the large sizes")
for cl in ALLC:
    x = rev[rev.cloud == cl]
    smallest = x[x.size_id != "pooled"].sort_values("N_tied").size_id.iloc[0]
    held = x[(x.size_id != "pooled") & (x.variant == "tied")]
    pooled = x[x.size_id == "pooled"].set_index("variant")
    sm = x[x.size_id == smallest].set_index("variant")
    item(f"{cl}: held-out sizes {len(held)}, points {int(pooled.loc['tied','n_points'])}; pooled mean residual "
         + ", ".join(f"{v} {s4(pooled.loc[v, 'mean_resid'])}" for v in MAIN)
         + f"; smallest size (N_tied {sm.N_tied.iloc[0]:.0f}, {int(sm.loc['tied','n_points'])} points) "
         + ", ".join(f"{v} {s4(sm.loc[v, 'mean_resid'])}" for v in MAIN))

ss = pd.read_csv(Path(__file__).resolve().parents[1] / "dm2_real_ladders" / "results" / "seed_sigma.csv")
item("Seed sd at width 96 (7 seeds, DM-2 seed_sigma.csv): " + ", ".join(
    f"{r.dataset} {r.sd:.4f}" for r in ss[ss.width == 96].itertuples()) + "; ratio of TS e5_c smallest-size residual "
     "to it: " + ", ".join(
    f"{ds} {rev[(rev.cloud == f'porian_{ds}_ts') & (rev.variant == 'e5_c') & (rev.size_id == '96.0')].mean_resid.iloc[0] / float(ss[(ss.width == 96) & (ss.dataset == ds)].sd.iloc[0]):.2f}"
    for ds in ("rw", "owt2")))

section("In-sample fits on every point of each cloud")
for cl in ALLC:
    item(f"{cl}: " + "; ".join(f"{v} rmse_in {f4(full.loc[(cl, v), 'rmse_in'])}, E {f4(full.loc[(cl, v), 'E'])}, "
                               f"alpha {f4(full.loc[(cl, v), 'alpha'])}, beta {f4(full.loc[(cl, v), 'beta'])}"
                               for v in MAIN))

section("Post hoc: BC clouds with D / N_tied >= 5 only (not preregistered)")
pf = pd.read_csv(R / "posthoc_bc_tpp5_full.csv").set_index(["cloud", "variant"])
plt_ = pd.read_csv(R / "posthoc_bc_tpp5_largest_third.csv").set_index(["cloud", "variant"])
prv = pd.read_csv(R / "posthoc_bc_tpp5_reverse.csv")
for cl in ("porian_rw_bc_tpp5", "porian_owt2_bc_tpp5"):
    item(f"{cl}: points {env['posthoc_bc_tpp5']['points'][cl]}; in-sample rmse_in " +
         ", ".join(f"{v} {f4(pf.loc[(cl, v), 'rmse_in'])}" for v in MAIN) + "; largest-third RMSE " +
         ", ".join(f"{v} {f4(plt_.loc[(cl, v), 'rmse'])}" for v in MAIN) +
         f"; e5_c-minus-tied {s4(plt_.loc[(cl, 'e5_c-minus-tied'), 'rmse'])}, e5_c-minus-tied_drop2 "
         f"{s4(plt_.loc[(cl, 'e5_c-minus-tied_drop2'), 'rmse'])}; reverse pooled mean residual " +
         ", ".join(f"{v} {s4(prv[(prv.cloud == cl) & (prv.variant == v) & (prv.size_id == 'pooled')].mean_resid.iloc[0])}"
                   for v in MAIN))

section("Constants and check-cloud sizes")
import e20lib as L  # noqa: E402
item(f"Count constants in e20lib.py: C_E5 {L.C_E5}, C_E5_M2 {L.C_E5_M2}, C_E5_LO {L.C_E5_LO}, C_E5_HI {L.C_E5_HI}; "
     f"V {L.V}; check clouds porian_rw_bc99 {len(L.load_cloud('porian_rw_bc99'))} runs, porian_owt2_bc99 "
     f"{len(L.load_cloud('porian_owt2_bc99'))} runs")
pre = {st: r[st]["input_sha256"]["readme_prereg"] for st in ("controls", "real_fits") if st in r}
item(f"README.md SHA-256 recorded by controls.py {pre.get('controls')}; by real_fits.py {pre.get('real_fits')}; "
     f"current {L.sha256(L.HERE / 'README.md')}; all equal {len(set(pre.values()) | {L.sha256(L.HERE / 'README.md')}) == 1}")

print("\n".join(LINES).lstrip("\n"))
