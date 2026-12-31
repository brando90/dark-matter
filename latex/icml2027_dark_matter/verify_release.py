"""Check rendered submission boundaries, section ordering, anonymity, fonts, source freshness, and build logs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess

from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main() -> None:
    paper = HERE / "00_main_icml2027.pdf"
    extended = HERE / "00_main_arxiv.pdf"
    tex_path = HERE / "00_main_icml2027.tex"
    bib_path = HERE / "refs.bib"
    report = HERE.parent / "mega_tech_report.pdf"
    report_tex = HERE.parent / "mega_tech_report.tex"

    text = tex_path.read_text()
    assert r"\usepackage{icml2027}" in text

    reader = PdfReader(paper)
    pages = [" ".join(p.extract_text().split()) for p in reader.pages]
    markers = {}
    for marker in (
        "Impact Statement",
        "Disclosure of AI Assistance",
        "take responsibility for the manuscript",
        "References",
    ):
        hits = [i + 1 for i, page in enumerate(pages) if marker in page]
        assert hits, f"Missing marker in PDF: {marker}"
        markers[marker] = hits[0]

    assert markers["Impact Statement"] <= markers["Disclosure of AI Assistance"] <= markers["take responsibility for the manuscript"] <= 8
    assert markers["take responsibility for the manuscript"] == 8
    assert markers["References"] == 9
    extra = PdfReader(extended)
    extra_pages = [" ".join(p.extract_text().split()) for p in extra.pages]
    assert extra_pages[:8] == pages[:8]
    assert len(extra_pages) == len(pages) + 1
    assert "Supplementary training observations" in extra_pages[-1]
    assert "Supplementary training observations" not in " ".join(pages)

    # Exact build parity and source-mtime freshness
    build_paper = HERE / "_build/00_main_icml2027.pdf"
    build_report = HERE.parent / "_build/mega_tech_report.pdf"
    assert paper.read_bytes() == build_paper.read_bytes()
    build_extended = HERE / "_build/00_main_arxiv.pdf"
    assert extended.read_bytes() == build_extended.read_bytes()
    for source in [tex_path, bib_path, HERE/"00_main_arxiv.tex", HERE/"995_exp41.tex", HERE/"figures/fig_exp41.pdf"]:
        assert build_extended.stat().st_mtime >= source.stat().st_mtime - 1, source
    for source in [*report_tex.parent.glob("results/[0-9]*.tex"), HERE/"figures/fig_exp41.pdf"]:
        assert build_report.stat().st_mtime >= source.stat().st_mtime - 1, source
    assert report.read_bytes() == build_report.read_bytes()
    assert build_paper.stat().st_mtime >= max(tex_path.stat().st_mtime, bib_path.stat().st_mtime) - 1.0, (
        "00_main_icml2027.pdf is older than 00_main_icml2027.tex or refs.bib; rebuild first!"
    )
    assert build_report.stat().st_mtime >= report_tex.stat().st_mtime - 1.0, (
        "mega_tech_report.pdf is older than mega_tech_report.tex; rebuild first!"
    )

    uris = []
    for page in [*reader.pages, *extra.pages]:
        for obj in page.get("/Annots", []):
            annotation = obj.get_object()
            action = annotation.get("/A", {})
            if action.get("/URI"):
                uris.append(str(action["/URI"]))

    searchable = text + "\n" + "\n".join(pages + uris) + str(reader.metadata)
    searchable += "\n".join(extra_pages) + str(extra.metadata)
    forbidden = (
        r"brandomiranda|brando90|brando9|Brando Miranda|/Users/|/lfs/|docs\.google\.com|"
        r"18b935f|c0f16b7|88e97f1|1cceede|78efc4b|eacf828|b0276e4|97953df|ffa76a9|40ce364|skampere|/dfs/|@gmail"
    )
    leaks = re.findall(forbidden, searchable, flags=re.IGNORECASE)
    assert not leaks, f"Identifying text or commit hash in submission: {leaks}"

    font_counts = {}
    for pdf in (paper, extended, report):
        output = subprocess.check_output(["pdffonts", str(pdf)], text=True)
        rows = [line for line in output.splitlines()[2:] if line.strip()]
        assert rows and "Type 3" not in output
        for line in rows:
            assert line.split()[-5] == "yes", "Unembedded font: " + line.split()[0]
        font_counts[pdf.name] = len(rows)

    logs = [HERE / "_build/00_main_arxiv.log", HERE / "_build/00_main_icml2027.log", HERE.parent / "_build/mega_tech_report.log"]
    underfull_counts = {}
    for log in logs:
        content = log.read_text(errors="replace")
        assert not re.search(r"Overfull \\[hv]box|undefined|^!", content, re.MULTILINE), str(log)
        underfull_counts[log.name] = len(re.findall(r"Underfull \\[hv]box", content))

    receipt = dict(
        paper_pages=len(pages), extended_pages=len(extra_pages),
        report_pages=len(PdfReader(report).pages),
        markers=markers,
        known_anonymity_leaks=0,
        overfull_boxes=0,
        underfull_warnings=underfull_counts,
        undefined_references=0,
        embedded_font_counts=font_counts,
        sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (tex_path, bib_path, paper, extended, report)
        },
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
