PATH := /Library/TeX/texbin:$(PATH)

main.pdf: main.tex references.bib $(wildcard figures/*)
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

clean:
	latexmk -C main.tex

.PHONY: clean
