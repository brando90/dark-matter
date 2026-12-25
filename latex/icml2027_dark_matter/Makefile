TEXBIN := /usr/local/texlive/2024/bin/universal-darwin
LATEXMK := $(TEXBIN)/latexmk

.PHONY: all clean figures verify

all: 00_main_icml2027.pdf

00_main_icml2027.pdf: 00_main_icml2027.tex refs.bib
	mkdir -p _build
	PATH="$(TEXBIN):$$PATH" $(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -outdir=_build 00_main_icml2027.tex
	cp _build/00_main_icml2027.pdf 00_main_icml2027.pdf

figures:
	/Users/brandomiranda/uv_envs/dark-matter2/bin/python make_figures.py

verify:
	/Users/brandomiranda/uv_envs/dark-matter2/bin/python verify_paper_numbers.py

clean:
	rm -rf _build
