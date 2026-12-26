"""Verify every numeric claim in Exp 30 RESULTS.md against out/summary.json."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
s = json.loads((HERE / "out" / "summary.json").read_text())
txt = (HERE / "RESULTS.md").read_text()

g1 = s["controls"]["G30_1"]
pa = s["part_a_equivalence_ucls"]
pb = s["part_b_c_cis"]

assert g1["passed"] is True
tokens = [
    f"{g1['null_coverage']}/40",
    f"{g1['planted_coverage']}/40",
    f"{g1['planted_reject_equiv_005']}/40",
    f"{pa['porian_rw_c0']['ucl95']:.4f}",
    f"{pa['porian_owt2_c0']['ucl95']:.4f}",
    f"{pa['e5_untied50k_c0']['ucl95']:.4f}",
    f"{pa['e5_tied8k_c0']['ucl95']:.4f}",
    f"{pa['chinchilla_clean_234']['ucl95']:.4f}",
    f"{pa['exp29_neox_c0']['ucl95']:.4f}",
    f"{pa['exp29_bpe8k_c0']['ucl95']:.4f}",
    f"[{pb['e5_cool20']['M1_c']['ci95'][0]:.3f}, {pb['e5_cool20']['M1_c']['ci95'][1]:.3f}]",
    f"[{pb['e5_cool20']['M_AV_c']['ci95'][0]:.3f}, {pb['e5_cool20']['M_AV_c']['ci95'][1]:.3f}]",
    f"[{pb['e5_const20']['M_AV_c']['ci95'][0]:.3f}, {pb['e5_const20']['M_AV_c']['ci95'][1]:.3f}]",
    f"[{pb['exp29_cool']['M1_c']['ci95'][0]:.3f}, {pb['exp29_cool']['M1_c']['ci95'][1]:.3f}]",
    f"[{pb['exp29_cool']['M_AV_c']['ci95'][0]:.3f}, {pb['exp29_cool']['M_AV_c']['ci95'][1]:.3f}]",
]
missing = [t for t in tokens if t not in txt]
assert not missing, f"Missing tokens in Exp 30 RESULTS.md: {missing}"
print(f"EXP 30 CHECK PASSED: {len(tokens)}/{len(tokens)} tokens verified")
