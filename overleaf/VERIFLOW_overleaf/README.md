# VERIFLOW paper: Overleaf project

Beyond Aggregate Verifier Quality: Does Error-Mode Heterogeneity Predict RLVR Failure?
A Pre-registered Matched-Rate Study.

## Compile on Overleaf
1. Overleaf > New Project > Upload Project > choose `VERIFLOW_overleaf.zip`.
2. Menu > Settings: Compiler `pdfLaTeX`, Main document `main.tex` (both are the defaults).
3. Click Recompile. Overleaf runs pdfLaTeX and BibTeX as often as needed.

## Layout
- `main.tex`: preamble, front matter, introduction, related work, theory, design.
- `sections/results.tex`, `sections/discussion.tex`, `sections/appendix.tex`: remaining sections.
- `generated/`: numbers, abstract result sentence and the verifier-grid table, generated from the result
  files by `paper/make_numbers.py` and `paper/make_appendix_tables.py` in the code repository. Do not edit by hand;
  edit the scripts or the source data and regenerate.
- `figures/`: vector PDF figures produced by the scripts in `figures/` of the code repository.
- `references.bib`: bibliography (natbib, `plainnat` style).

The source of truth is `paper/` in https://github.com/Alyssa-286/VERIFLOW; this folder is built from it by
`paper/make_overleaf.py`.
