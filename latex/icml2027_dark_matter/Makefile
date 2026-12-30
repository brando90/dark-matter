TEXBIN ?= /usr/local/texlive/2024/bin/universal-darwin
LATEXMK ?= $(shell command -v latexmk || echo $(TEXBIN)/latexmk)
PYTHON ?= python3

.PHONY: all clean figures verify

all: 00_main_icml2027.pdf

00_main_icml2027.pdf: 00_main_icml2027.tex refs.bib
	mkdir -p _build
	PATH="$(TEXBIN):$$PATH" $(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -outdir=_build 00_main_icml2027.tex
	cp _build/00_main_icml2027.pdf 00_main_icml2027.pdf

figures:
	$(PYTHON) make_figures.py

verify: 00_main_icml2027.pdf
	$(PYTHON) verify_paper_numbers.py
	PATH="$(TEXBIN):$$PATH" $(PYTHON) verify_release.py

clean:
	rm -rf _build
