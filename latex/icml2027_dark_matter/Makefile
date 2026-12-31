TEXBIN ?= /usr/local/texlive/2024/bin/universal-darwin
LATEXMK ?= $(shell command -v latexmk || echo $(TEXBIN)/latexmk)
PYTHON ?= python3

.PHONY: all clean figures verify

all: 00_main_icml2027.pdf 00_main_arxiv.pdf

00_main_arxiv.pdf: 00_main_arxiv.tex 995_exp41.tex

00_main_icml2027.pdf 00_main_arxiv.pdf: 00_main_icml2027.tex refs.bib $(wildcard figures/*.pdf)
	mkdir -p _build
	PATH="$(TEXBIN):$$PATH" $(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -outdir=_build $(basename $@).tex
	cp _build/$@ $@

figures:
	$(PYTHON) make_figures.py
	$(PYTHON) ../../experiments/41_large_width_count_and_fresh_tokens_start_30Dec2026/plot41.py
	$(PYTHON) ../../experiments/41_large_width_count_and_fresh_tokens_start_30Dec2026/supplement41.py

verify: all
	$(PYTHON) verify_paper_numbers.py
	PATH="$(TEXBIN):$$PATH" $(PYTHON) verify_release.py

clean:
	rm -rf _build
