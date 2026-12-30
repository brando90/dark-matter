#!/usr/bin/env python3
"""POST-HOC sensitivity for Experiment 39 (NOT pre-registered; written after run_exp39.py).

Inspection of out/pvalues.csv showed two limits of the frozen extraction rule:
  1. The same test can enter twice: a raw p and its within-experiment Holm value
     (e.g. p=0.000488 and p_Holm=0.0020 for the Exp 36C-1 repeated-step effect).
  2. Values written as list continuations ("$p=0.0459$ and $0.0100$",
     "$p=0.085, 0.095$", "$p=0.567$--$0.647$") are not matched.
This script (a) adds list-continuation values found by a mechanical regex right
after each matched p-value, and (b) merges each raw/adjusted pair that the
manuscript reports in the same parenthetical for the same test, keeping the
raw value (standard paper-wide Holm practice). Reported as exploratory only.
"""
from __future__ import annotations

import json
import re
import subprocess

from run_exp39 import (FROZEN_COMMIT, NUM, OUT, P_RE, REPO, TEX_PATH, by, extract, holm,
                       main_body, parse_number)

CONT_RE = re.compile(r"^\$?\s*(?:,|and|--|/)\s*\$?\s*" + NUM + r"(?![\d.])")

# Same-test raw/adjusted pairs, each in one parenthetical of the frozen manuscript
# (checked by eye against out/pvalues.csv context column): drop the adjusted copy.
SAME_TEST_ADJUSTED = [
    ("holm", 0.0020),        # raw p=0.000488, Exp 36C-1 repeated-step effect
    ("holm", 0.0180),        # p_TOST=0.0060, Exp 36C-1 fresh-token equivalence
    ("holm", 0.0614),        # raw p=0.0307, untying difference-in-differences
]
# Not merged: StripedHyena sign-flip p=0.750 / p_Holm=1.000 (line 167), because the
# (holm, 1.000) key also stands for a different test at line 288.

# Found by the Light QA pass (Codex, 12-30-2026): table p-values outside the frozen syntax.
#   line 157 "$p\!=\!.750$" and line 158 "$p_{18}\!=\!7.6\mathrm{e}{-6}$" repeat tests already in
#   the family (0.750 and 7.63e-6), so they are not added.
#   Table 4 lines 332-333 report untagged p-values in the c ~ 0.04 column: owt2 .020, rw .015.
UNTAGGED_TABLE = [(332, 0.020), (333, 0.015)]


def main() -> None:
    tex = subprocess.run(["git", "-C", str(REPO), "show", f"{FROZEN_COMMIT}:{TEX_PATH}"],
                         check=True, capture_output=True, text=True).stdout
    body, start = main_body(tex)
    reported, _ = extract(body, start)
    cont = []
    for i, line in enumerate(body, start=start):
        for m in P_RE.finditer(line):
            if m.group("rel") not in ("=", "\\approx"):
                continue
            tail = line[m.end():]
            while True:
                c = CONT_RE.match(tail)
                if not c or "." not in c.group("num") or parse_number(c.group("num")) > 1.0:
                    break  # only decimal values in [0, 1]; integers here are counts such as "$9$-width"
                cont.append({"line": i, "subscript_class": "raw(continuation)",
                             "value": parse_number(c.group("num")), "raw_text": c.group(0)})
                tail = tail[c.end():]
    fam = {}
    for r in reported:
        fam.setdefault((r["subscript_class"], r["value"]), r)
    for cls, val in SAME_TEST_ADJUSTED:
        key = next(k for k in fam if k[0] == cls and abs(k[1] - val) < 1e-12)
        del fam[key]
    entries = list(fam.values()) + cont + [
        {"line": ln, "subscript_class": "raw(untagged table)", "value": v} for ln, v in UNTAGGED_TABLE]
    p = [e["value"] for e in entries]
    h, b = holm(p), by(p)
    S = [(e, hr, br) for e, hr, br in zip(entries, h, b) if e["value"] < 0.05]
    out = {
        "label": "POST-HOC exploratory sensitivity (not pre-registered)",
        "continuations_found": [(c["line"], c["value"]) for c in cont],
        "untagged_table_values_added": UNTAGGED_TABLE,
        "M": len(entries),
        "S": len(S),
        "S_survive_holm": sum(hr for _, hr, _ in S),
        "S_survive_by": sum(br for _, _, br in S),
        "S_survivors_holm": sorted((e["subscript_class"], e["value"], e["line"]) for e, hr, _ in S if hr),
        "S_fail_holm": sorted((e["subscript_class"], e["value"], e["line"]) for e, hr, _ in S if not hr),
        "repeated_step_raw_0p000488_survives_holm": any(
            abs(e["value"] - 0.000488) < 1e-12 and hr for e, hr, _ in S),
    }
    (OUT / "posthoc_sensitivity.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
