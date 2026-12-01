#!/usr/bin/env python3
"""Experiment 22 (12-01-2026) provenance check for results.md (pattern of folder 19's check_results_md.py).

Every number in a results.md table row must appear in the numbered items of results/report_numbers.txt that the row
cites in its last column. Also checks: the verdict line of results.md equals the verdict in results/verdict.json, the
file names the model and harness, and it ends with a `TLDR-end: [dark-matter: exp 22]` line. Prose checks (QA_22.md findings 1 and 2): the w320 c_w value
and the 32k/50k c_tie <= 0 counts stated in the prose.
Standard library only:  python3 -I check_results_md.py   (exit 0 = all checks pass)
"""
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
items = {}
for line in (HERE / "results" / "report_numbers.txt").read_text(encoding="utf-8").splitlines():
    m = re.match(r"^(\d+)\. (.*)$", line)
    if m:
        items[int(m.group(1))] = m.group(2)

TOKEN = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?(?:e[-+]?\d+)?%?")


def numbers(text):
    return [t.lstrip("+").rstrip("%").rstrip(",") for t in TOKEN.findall(text)]


def present(token, haystack):
    return re.search(r"(?<![\w.])" + re.escape(token) + r"(?!\d|\.\d|e[-+]?\d|,\d)", haystack) is not None


SEPARATOR = re.compile(r"^\|[\s:|-]+\|?$")
md = (HERE / "results.md").read_text(encoding="utf-8")
md_lines = md.splitlines()
rows = tokens = failures = 0
for k, line in enumerate(md_lines):
    if not line.startswith("|") or SEPARATOR.match(line):
        continue
    if k + 1 < len(md_lines) and SEPARATOR.match(md_lines[k + 1]):
        continue
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    cited = cells[-1]
    if not re.fullmatch(r"\d+(, \d+)*", cited):
        print(f"FAIL last cell is not a list of item numbers ({cited[:30]!r}): {cells[0][:70]}")
        failures += 1
        continue
    ids = [int(x) for x in cited.split(", ")]
    if any(i not in items for i in ids):
        print(f"FAIL row cites a missing item {ids}: {cells[0][:70]}")
        failures += 1
        continue
    hay = " ".join(items[i] for i in ids)
    rows += 1
    for cell in cells[:-1]:
        for tok in numbers(cell):
            tokens += 1
            if not present(tok, hay):
                failures += 1
                print(f"FAIL number {tok!r} not in item(s) {ids}: {cells[0][:70]}")

verdict = json.loads((HERE / "results" / "verdict.json").read_text())["verdict"]
if f"**Verdict: {verdict}**" not in md:
    print(f"FAIL results.md does not state the verdict of verdict.json: {verdict}")
    failures += 1
for need in ("claude-opus-5-5", "Claude Code"):
    if need not in md:
        print(f"FAIL results.md does not name {need!r}")
        failures += 1
last = [ln for ln in md_lines if ln.strip()][-1]
if not last.startswith("**TLDR-end:** [dark-matter: exp 22]") and not last.startswith("TLDR-end: [dark-matter: exp 22]"):
    print("FAIL results.md does not end with the TLDR-end line")
    failures += 1
# Prose checks added after QA_22.md findings 1 and 2 (table checks skip prose lines).
# (a) every prose "to X at w320" value equals const@20 c_w[320] rounded directly from the raw float.
raw320 = json.loads((HERE / "results" / "check2_width.json").read_text())["width_const@20"]["alt"]["c_w"]["320"]
prose = [ln for ln in md_lines if not ln.startswith("|")]
for ln in prose:
    for val in re.findall(r"to ([-+]?\d+\.\d+) at w320", ln):
        if val.lstrip("+") != f"{raw320:.{len(val.split('.')[1])}f}":
            print(f"FAIL prose w320 value {val} is not const@20 c_w[320] = {raw320} rounded once")
            failures += 1
# (b) the prose count of c_tie <= 0 at 32k and 50k matches results/c_tie.csv.
ct = list(csv.DictReader((HERE / "results" / "c_tie.csv").open(encoding="utf-8")))
for vocab, label in ((32768, "32k"), (50432, "50k")):
    sel = [r for r in ct if int(r["V"]) == vocab]
    n_le0 = sum(float(r["c_tie"]) <= 0 for r in sel)
    want = f"all {len(sel)} slices" if n_le0 == len(sel) else f"{n_le0} of {len(sel)} slices"
    if not re.search(rf"at {label} on {re.escape(want)}", md):
        print(f"FAIL results.md does not state c_tie <= 0 at {label} on {want}")
        failures += 1
print(f"rows checked {rows}, number tokens checked {tokens}, failures {failures}")
sys.exit(1 if failures else 0)
