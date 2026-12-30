#!/usr/bin/env python3
"""Experiment 39: paper-wide multiplicity audit of every main-body p-value.

Follows PREREG.md (committed at bdd2b0c before this script existed).
Reads the frozen manuscript blob at commit 22ee157, extracts every reported
p-value in the main body (abstract through the line before the Impact
Statement), and applies paper-wide Holm and Benjamini-Yekutieli corrections.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = HERE / "out"
FROZEN_COMMIT = "22ee157"
TEX_PATH = "latex/icml2027_dark_matter/00_main_icml2027.tex"
ALPHA = 0.05

# p, optional subscript, relation, number.
NUM = r"(?P<num>\d+(?:\.\d+)?(?:\s*\\times\s*10\^\{?\s*-?\s*\d+\s*\}?|e-?\d+)?)"
SUB = r"(?:_\{(?P<subb>[^{}]*(?:\{[^{}]*\}[^{}]*)*)\}|_(?P<subc>[A-Za-z0-9]))?"
REL = r"\s*(?P<rel>=|\\approx|<|\\le|\\leq|>|\\ge|\\geq)\s*"
P_RE = re.compile(r"(?<![A-Za-z\\])p" + SUB + REL + NUM)


def parse_number(s: str) -> float:
    s = s.replace(" ", "")
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\\times10\^\{?(-?\d+)\}?", s)
    if m:
        return float(m.group(1)) * 10.0 ** int(m.group(2))
    return float(s)


def subscript_class(sub: str | None) -> str:
    if not sub:
        return "raw"
    t = sub.replace("\\mathrm", "").replace("\\text", "").replace("{", "").replace("}", "").strip()
    low = t.lower()
    if low in ("raw", ""):
        return "raw"
    if low == "holm":
        return "holm"
    if low == "tol":
        return "tol"
    return "other:" + t


def extract(lines: list[str], start_line: int = 1) -> tuple[list[dict], list[dict]]:
    """Return (reported values, thresholds) from the given lines."""
    reported, thresholds = [], []
    for i, line in enumerate(lines, start=start_line):
        for m in P_RE.finditer(line):
            sub = m.group("subb") if m.group("subb") is not None else m.group("subc")
            rel = m.group("rel")
            rec = {
                "line": i,
                "subscript_class": subscript_class(sub),
                "relation": rel,
                "raw_text": m.group(0),
                "value": parse_number(m.group("num")),
                "context": line[max(0, m.start() - 110): m.end() + 40].replace("\n", " "),
            }
            if rel in ("=", "\\approx"):
                reported.append(rec)
            else:
                thresholds.append(rec)
    return reported, thresholds


def holm(pvals: list[float], alpha: float = ALPHA) -> list[bool]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    reject = [False] * m
    for rank, i in enumerate(order):
        if pvals[i] <= alpha / (m - rank):
            reject[i] = True
        else:
            break
    return reject


def holm_adjusted(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def by(pvals: list[float], q: float = ALPHA) -> list[bool]:
    m = len(pvals)
    cm = sum(1.0 / k for k in range(1, m + 1))
    order = sorted(range(m), key=lambda i: pvals[i])
    kmax = 0
    for rank, i in enumerate(order, start=1):
        if pvals[i] <= rank * q / (m * cm):
            kmax = rank
    reject = [False] * m
    for rank, i in enumerate(order, start=1):
        if rank <= kmax:
            reject[i] = True
    return reject


def main_body(tex: str) -> tuple[list[str], int]:
    lines = tex.splitlines()
    start = next(i for i, l in enumerate(lines) if "\\begin{abstract}" in l)
    end = next(i for i, l in enumerate(lines) if "\\section*{Impact Statement}" in l)
    return lines[start:end], start + 1


HEADLINE = {
    "H39-1a Exp36C-1 repeated-step effect": ("holm", 0.0020),
    "H39-1b Exp38 Wilcoxon residual shrinkage": ("holm", 1.25e-18),
    "H39-1c Exp38 McNemar false-rejection reduction": ("holm", 1.21e-4),
}
EQUIV = ("holm", 0.0180)


def run_family(entries: list[dict]) -> dict:
    p = [e["value"] for e in entries]
    h = holm(p)
    b = by(p)
    adj = holm_adjusted(p)
    for e, hr, br, a in zip(entries, h, b, adj):
        e["holm_reject"] = hr
        e["by_reject"] = br
        e["paperwide_holm_adjusted"] = a
    S = [e for e in entries if e["value"] < ALPHA]
    return {
        "M": len(entries),
        "S": len(S),
        "S_survive_holm": sum(e["holm_reject"] for e in S),
        "S_survive_by": sum(e["by_reject"] for e in S),
        "S_fail_holm": [(e["subscript_class"], e["value"], e["line"]) for e in S if not e["holm_reject"]],
        "S_fail_by": [(e["subscript_class"], e["value"], e["line"]) for e in S if not e["by_reject"]],
    }


def norm_key(cls: str, val: float) -> tuple[str, str]:
    """Exact normalized key: subscript class plus the value at 12 significant digits."""
    return cls, f"{val:.12g}"


def lookup(entries, cls, val):
    hits = [e for e in entries if norm_key(e["subscript_class"], e["value"]) == norm_key(cls, val)]
    assert len(hits) <= 1, f"ambiguous key {cls} {val}"
    return hits[0] if hits else None


def compute() -> tuple[dict, list[dict], list[dict]]:
    """Recompute everything from the frozen blob. Returns (summary, primary entries, thresholds)."""
    tex = subprocess.run(["git", "-C", str(REPO), "show", f"{FROZEN_COMMIT}:{TEX_PATH}"],
                         check=True, capture_output=True, text=True).stdout
    blob = subprocess.run(["git", "-C", str(REPO), "rev-parse", f"{FROZEN_COMMIT}:{TEX_PATH}"],
                          check=True, capture_output=True, text=True).stdout.strip()
    body, start_line = main_body(tex)
    reported, thresholds = extract(body, start_line)

    # Primary family: dedup by (class, value); keep first occurrence, record all lines.
    seen: dict[tuple, dict] = {}
    for r in reported:
        key = (r["subscript_class"], r["value"])
        if key not in seen:
            seen[key] = dict(r, occurrences=[r["line"]])
        else:
            seen[key]["occurrences"].append(r["line"])
    primary = list(seen.values())
    allocc = [dict(r) for r in reported]

    fam_primary = run_family(primary)
    fam_all = run_family(allocc)

    h1 = {}
    for name, (cls, val) in HEADLINE.items():
        e = lookup(primary, cls, val)
        h1[name] = None if e is None else {"found": True, "holm_reject": e["holm_reject"],
                                            "by_reject": e["by_reject"], "line": e["line"],
                                            "paperwide_holm_adjusted": e["paperwide_holm_adjusted"]}
    h1_missing = [k for k, v in h1.items() if v is None]
    h1_supported = (not h1_missing) and all(v["holm_reject"] for v in h1.values())
    eq = lookup(primary, *EQUIV)

    summary = {
        "frozen_commit": FROZEN_COMMIT,
        "tex_blob": blob,
        "tex_sha256": hashlib.sha256(tex.encode()).hexdigest(),
        "main_body_lines": [start_line, start_line + len(body) - 1],
        "n_reported_occurrences": len(reported),
        "n_threshold_occurrences": len(thresholds),
        "primary": fam_primary,
        "no_dedup_sensitivity": fam_all,
        "H39_1": {"per_test": h1, "missing": h1_missing,
                  "verdict": "SUPPORTED" if h1_supported else "NOT SUPPORTED"},
        "H39_2": {"k_fail_holm": len(fam_primary["S_fail_holm"]), "S": fam_primary["S"],
                  "verdict": "SUPPORTED" if fam_primary["S_fail_holm"] else "NOT SUPPORTED",
                  "equivalence_0p0180_found": eq is not None,
                  "equivalence_0p0180_fails_holm": (eq is not None and not eq["holm_reject"])},
    }
    return summary, primary, thresholds


def main() -> None:
    summary, primary, thresholds = compute()
    fam_primary, fam_all = summary["primary"], summary["no_dedup_sensitivity"]
    h1_missing = summary["H39_1"]["missing"]
    OUT.mkdir(exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    cols = ["line", "occurrences", "subscript_class", "relation", "value", "paperwide_holm_adjusted",
            "holm_reject", "by_reject", "raw_text", "context"]
    with open(OUT / "pvalues.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for e in sorted(primary, key=lambda e: e["value"]):
            w.writerow(dict(e, occurrences=";".join(map(str, e["occurrences"]))))
    with open(OUT / "thresholds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["line", "subscript_class", "relation", "value", "raw_text", "context"],
                           extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for e in thresholds:
            w.writerow(e)
    print(json.dumps({k: summary[k] for k in ("n_reported_occurrences", "n_threshold_occurrences")}, indent=1))
    print("primary", json.dumps(fam_primary))
    print("no_dedup", json.dumps(fam_all))
    print("H39-1", summary["H39_1"]["verdict"], h1_missing)
    print("H39-2", summary["H39_2"])


if __name__ == "__main__":
    main()
