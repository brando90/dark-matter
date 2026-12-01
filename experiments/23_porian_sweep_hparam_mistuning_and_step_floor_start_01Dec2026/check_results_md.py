"""Check results.md against results/report_numbers.txt and the reporting rules (12-01-2026). Exit 0 iff all pass.

    python -P check_results_md.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
md = (HERE / "results.md").read_text()
nums = {}
for line in (HERE / "results" / "report_numbers.txt").read_text().splitlines():
    k, _, v = line.partition(" = ")
    nums[k] = v
fails = []


def need(text, why):
    if text not in md:
        fails.append(f"missing {text!r} ({why})")


V = ["fixed_b64_lr3e3_b95", "fixed_b128_lr3e3_b99"]
need(f"**{nums['verdict']}.**", "verdict")
need(f"gives **{nums['conditional_table_reading']}**", "conditional reading")
for k in ["n_runs", "n_seed_runs"]:
    need(f"{nums[k]} sweep runs" if k == "n_runs" else f"{nums[k]} seed runs", k)
for n in V:
    need(f"| {nums[f'G1_cover_{n}']} | no |", f"G1 coverage {n}")
    need(f"{nums[f'G2_detected_{n}']} (median {nums[f'G2_median_delta_{n}']}, truth {nums[f'G2_true_delta_{n}']})", n)
    for env in ("top3", "min"):
        need(nums[f"delta_{n}_{env}"], f"delta {n} {env}")
    for f in ("step_batch", "lr", "beta2"):
        need(nums[f"marg_{n}_{f}"], f"marginal {n} {f}")
need(f"| {nums['G1_median_bias_top3_w96']} (min envelope {nums['G1_median_bias_min_w96']}) | no |", "G1 bias w96")
need(f"| {nums['G1_median_bias_top3_w128']} (min envelope {nums['G1_median_bias_min_w128']}) | yes |", "G1 bias w128")
need(f"| {nums['G2_tiny_cut']} | yes |", "G2 cut")
need(f"in {nums['G2_large_cut_info']} G2 replicates", "G2 large info")
need(f"in {nums['G1_tiny_cut_info']} G1 replicates", "G1 tiny info")
need(f"`C_step` = `C_lr` = {nums['G2_C_step']}", "G2 scale")
assert nums["G2_C_step"] == nums["G2_C_lr"]
for env in ("top3", "min"):
    need(nums[f"delta_TS_{env}"], f"delta TS {env}")
for w in (96, 128, 224, 320, 480, 640, 832):
    g = lambda k: nums[f"w{w}_{k}"]  # noqa: E731
    row = (f"| {w} | {g('configurations')} | {g('N_nonemb')} | {g('N_tied')} | {g('N_e5')} | {g('DN_maxstep')} | "
           f"{g('DN_logged')} | {g('seed_sd')} | {g('env_top3_raw')} | {g('env_top3_bias')} | {g('env_top3_corr')} | "
           f"{g('env_min_corr')} | {g('best')} |")
    need(row, f"width row {w}")
    gr = (f"| {w} | {nums[f'gap_{V[0]}_w{w}']} ({nums[f'steps_{V[0]}_w{w}']}) | "
          f"{nums[f'gap_{V[1]}_w{w}']} ({nums[f'steps_{V[1]}_w{w}']}) | {nums[f'gap_TS_w{w}']} |")
    need(gr, f"gap row {w}")
for cnt, lab in (("N_e5", "N_e5 (primary)"), ("N_nonemb", "N_nonemb"), ("N_tied", "N_tied")):
    for ho in ("tiny", "large"):
        v = nums[f"heldout_{ho}_{cnt}"]
        b, h, r = re.match(r"base ([0-9.]+), hparam ([0-9.]+), reduction (-?[0-9.]+%)", v).groups()
        tb, th = re.match(r"base ([0-9.]+), hparam ([0-9.]+)", nums[f"heldout_{ho}_{cnt}_train"]).groups()
        need(f"| {lab} | {nums[f'heldout_{ho}_{cnt}_n']} | {b} | {h} | {r} | {tb} / {th} |", f"heldout {ho} {cnt}")
        assert float(r[:-1]) < 30, "criterion 2 text says it fails"
for lad, lab in (("fixed_b64_lr3e3_b95", "`fixed_b64_lr3e3_b95`"), ("L_env_top3_corr", "L_env (top-3, corrected)")):
    for cnt in ("N_e5", "N_nonemb", "N_tied"):
        T, p, d, bu, c = re.match(r"T ([0-9.]+), p ([0-9.]+), detect (\w+), B_used (\d+), collapsed (\w+)",
                                  nums[f"lrt_{lad}_{cnt}"]).groups()
        assert bu == "1000"
        yn = lambda s: "yes" if s == "True" else "no"  # noqa: E731
        need(f"| {lab} | {cnt} | {T} | {p} | {yn(d)} | {yn(c)} |", f"lrt {lad} {cnt}")
for k in ["D1_cover_fixed_b64_lr3e3_b95", "D1_cover_fixed_b128_lr3e3_b99"]:
    need(nums[k], k)
need(f"median bias of {nums['D1_bias_w96']}", "D1 bias")
need(f"best training RMSE ({nums['D2_best_train']})", "D2 train")
need(f"tiny end at {nums['D2_test_range']}", "D2 range")
need(f"also gives {nums['D2_no_step_test']}", "D2 no step")
need(f"That is a {nums['D2_reduction_vs_base']} cut", "D2 reduction")
# prose numbers added after QA_23 finding 3
need(f"{nums['D3_w96_bs16']} at bs 16 to {nums['D3_w96_bs128']} at bs 128 at w96", "D3 w96 sentence")
need(f"({nums['D3_w832_bs16']} at\nbs 16, {nums['D3_w832_bs256']} at bs 256)", "D3 w832")
for w in ("96", "128"):
    b16, b32, b64, b128 = (float(nums[f"D3_w{w}_bs{b}"]) for b in (16, 32, 64, 128))
    assert b16 < b32 < b64 < b128, "D3 text says loss rises monotonically with bs at 96 and 128"
assert [float(nums[f"D3_w832_bs{b}"]) for b in (16, 32, 64, 128, 256)] == sorted(
    (float(nums[f"D3_w832_bs{b}"]) for b in (16, 32, 64, 128, 256)), reverse=True), "D3 w832 falls up to bs 256"
need(f"using {nums['TS_w96_setting']},", "TS w96 setting")
zt, cs = re.match(r"zeta ([0-9.]+), C_step (\S+)", nums["heldout_tiny_N_e5_C_step_zeta"]).groups()
need(f"zeta at its bound of {zt} with\n`C_step` = {cs}", "tiny-end step-term fit")
assert zt == "5.0", "results.md says zeta sits at its upper bound 5.0"
assert [nums[f"seed_tpp_w{w}"] for w in (96, 128)] == ["20", "20"], "seed tpp about 20 at 96, 128"
assert [nums[f"seed_tpp_w{w}"] for w in (224, 320, 480)] == ["200"] * 3, "seed tpp about 200 at 224-480"
need("about 20 for\n  widths 96 and 128 but about 200 for 224–480", "seed tpp sentence")
need(f"finishing at {nums['log_controls_done']}, before the real-data run started at {nums['log_real_start']})",
     "run_log timestamps")
need(f"{nums['cpu_s']} CPU seconds", "cpu")
need(f"({nums['cpu_core_hours']} CPU-core-hours)", "core hours")
need(f"Python {nums['python']}", "python")
need(nums["host"], "host")
# reporting rules
for word in (r"\barms?\b", r"\bcells?\b"):
    if re.search(word, md, flags=re.I):
        fails.append(f"forbidden term {word}")
need("12-01-2026", "prose date")
if re.search(r"2026-12-01|12/01/2026", md):
    fails.append("non MM-DD-YYYY date in prose")
need("Claude Code", "harness")
need("claude-opus-5-5", "model id")
need("executed Python CPU fits", "provenance statement")
need("effort", "effort named")
last = md.rstrip().splitlines()[-1]
if not last.startswith("TLDR-end: [dark-matter: exp 23] "):
    fails.append("last line is not TLDR-end: [dark-matter: exp 23] ...")
if "Opus 5.5" not in last:
    fails.append("TLDR-end does not name the model")
if fails:
    print("\n".join("FAIL " + f for f in fails))
    sys.exit(1)
print(f"PASS check_results_md: {len(nums)} report numbers loaded, all quoted values and rules match")
