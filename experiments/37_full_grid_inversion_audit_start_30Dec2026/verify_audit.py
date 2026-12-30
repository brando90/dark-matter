"""Verify saved audit completeness and the acceptance-set claims without refitting."""
from pathlib import Path
import hashlib
import json
import math

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"


def verify(rows, summary):
    assert len(rows) == summary["n_evaluations"] == 153
    assert set(summary["cases"]) == {"porian_rw", "porian_owt2", "exp35_joint_means"}
    for name, case in summary["cases"].items():
        rr = sorted((r for r in rows if r["case"] == name), key=lambda r: r["margin"])
        assert len(rr) == case["n_margins"] == 51
        assert [r["margin"] for r in rr] == [k / 100 for k in range(51)]
        assert [r["grid_index"] for r in rr] == list(range(51))
        for row in rr:
            assert math.isfinite(row["p_val"]) and 0.005 <= row["p_val"] <= 1.0
            assert abs(row["p_val"] * 200 - round(row["p_val"] * 200)) < 1e-9
            assert row["reject_h0"] == (row["p_val"] < 0.05)
            assert row["delta0"] == row["margin"]
        accepted = [r["margin"] for r in rr if not r["reject_h0"]]
        rejected = [r["margin"] for r in rr if r["reject_h0"]]
        max_acc = max(accepted, default=None)
        assert case["largest_nonrejected"] == max_acc
        assert case["first_rejected"] == min(rejected, default=None)
        expected_suffix = next((k / 100 for k in range(51) if max_acc is None or k / 100 > max_acc), None)
        assert case["rejection_suffix_start"] == expected_suffix
        bound = case["binary_bound"]
        missing = [x for x in accepted if bound is not None and x > bound + 1e-12]
        assert case["accepted_above_binary"] == missing
        assert case["numerical_gate_pass"] == (not missing)
        reversals = [[a["margin"], b["margin"]] for a, b in zip(rr, rr[1:])
                     if a["reject_h0"] and not b["reject_h0"]]
        assert case["reject_to_accept_transitions"] == reversals
        assert case["monotone_decisions"] == (not reversals)
        # On a monotone grid the binary return must equal the first rejection.
        if not reversals:
            assert bound == min(rejected, default=None)
    assert summary["numerical_gate_pass"] == all(c["numerical_gate_pass"] for c in summary["cases"].values())
    assert summary["all_monotone"] == all(c["monotone_decisions"] for c in summary["cases"].values())
    assert summary["statistical_coverage_validated"] is False


if __name__ == "__main__":
    rows = [json.loads(line) for line in (OUT / "margins.jsonl").read_text().splitlines()]
    summary = json.loads((OUT / "summary.json").read_text())
    verify(rows, summary)
    manifest = json.loads((OUT / "manifest.json").read_text())
    for rel, expected in manifest["sources"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == expected, rel
    bad = json.loads(json.dumps(summary))
    bad["cases"]["porian_rw"]["binary_bound"] = 0.01
    mutants = [(rows[:-1], summary), (rows + rows[:1], summary), (rows, bad)]
    for rr, ss in mutants:
        try:
            verify(rr, ss)
        except AssertionError:
            pass
        else:
            raise AssertionError("Verifier accepted an incomplete, duplicate, or false-bound mutation")
    print(f"PASS: 153/153 margins, 3/3 cases, {len(manifest['sources'])}/{len(manifest['sources'])} source hashes, 3/3 negative mutations")
