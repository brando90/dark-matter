"""Check rendered submission boundaries, anonymity, fonts, and both build logs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess

from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    paper = HERE / "00_main_icml2027.pdf"
    report = HERE.parent / "mega_tech_report.pdf"
    text = (HERE / "00_main_icml2027.tex").read_text()
    assert r"\usepackage{icml2027}" in text
    reader = PdfReader(paper)
    pages = [" ".join(p.extract_text().split()) for p in reader.pages]
    markers = {}
    for marker in ("Impact Statement", "Disclosure of AI Assistance", "take responsibility for the manuscript", "References"):
        hits = [i + 1 for i, page in enumerate(pages) if marker in page]
        assert hits, marker
        markers[marker] = hits[0]
    assert markers["Impact Statement"] <= 8
    assert markers["take responsibility for the manuscript"] <= 8
    assert markers["References"] >= markers["take responsibility for the manuscript"]
    assert paper.read_bytes() == (HERE / "_build/00_main_icml2027.pdf").read_bytes()
    assert report.read_bytes() == (HERE.parent / "_build/mega_tech_report.pdf").read_bytes()
    uris = []
    for page in reader.pages:
        for obj in page.get("/Annots", []):
            annotation = obj.get_object()
            action = annotation.get("/A", {})
            if action.get("/URI"):
                uris.append(str(action["/URI"]))
    searchable = text + "\n" + "\n".join(pages + uris) + str(reader.metadata)
    forbidden = r"brandomiranda|brando90|brando9|Brando Miranda|/Users/|/lfs/|docs\.google\.com|18b935f|c0f16b7"
    leaks = re.findall(forbidden, searchable, flags=re.IGNORECASE)
    assert not leaks, "Identifying text or links in submission"
    font_counts = {}
    for pdf in (paper, report):
        output = subprocess.check_output(["pdffonts", str(pdf)], text=True)
        rows = [line for line in output.splitlines()[2:] if line.strip()]
        assert rows and "Type 3" not in output
        for line in rows:
            # pdffonts columns: name, variable-width type, encoding, emb, sub, uni, object, ID.
            assert line.split()[-5] == "yes", "Unembedded font: " + line.split()[0]
        font_counts[pdf.name] = len(rows)
    logs = [HERE / "_build/00_main_icml2027.log", HERE.parent / "_build/mega_tech_report.log"]
    for log in logs:
        content = log.read_text(errors="replace")
        assert not re.search(r"Overfull \\[hv]box|undefined|^!", content, re.MULTILINE), str(log)
    receipt = dict(paper_pages=len(pages), report_pages=len(PdfReader(report).pages),
                   markers=markers, known_anonymity_leaks=0, overfull_boxes=0,
                   undefined_references=0, embedded_font_counts=font_counts,
                   sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (paper, report)})
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
