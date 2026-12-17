#!/usr/bin/env python
"""Build a self-contained Overleaf project from paper/ and figures/out/.

Writes overleaf/VERIFLOW_overleaf/ (flat project: main.tex at the root, figures in figures/) and
overleaf/VERIFLOW_overleaf.zip (the same files at the zip root, ready for Overleaf "New Project > Upload Project").
Run paper/make_numbers.py and paper/make_appendix_tables.py first so generated/ is current. Standard library only.
"""

from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
FIGS = ROOT / "figures" / "out"
OUT = ROOT / "overleaf" / "VERIFLOW_overleaf"
ZIP = ROOT / "overleaf" / "VERIFLOW_overleaf.zip"

README = """# VERIFLOW paper: Overleaf project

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
"""


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "sections").mkdir(parents=True)
    (OUT / "generated").mkdir()
    (OUT / "figures").mkdir()

    main_tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    old = "\\graphicspath{{../figures/out/}}"
    assert main_tex.count(old) == 1, "expected exactly one \\graphicspath in paper/main.tex"
    (OUT / "main.tex").write_text(main_tex.replace(old, "\\graphicspath{{figures/}}"), encoding="utf-8")

    tex_files = [OUT / "main.tex"]
    for sub in ("sections", "generated"):
        for f in sorted((PAPER / sub).glob("*.tex")):
            shutil.copy2(f, OUT / sub / f.name)
            tex_files.append(OUT / sub / f.name)
    shutil.copy2(PAPER / "references.bib", OUT / "references.bib")

    figs = set()
    for f in tex_files:
        figs.update(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", f.read_text(encoding="utf-8")))
    for name in sorted(figs):
        src = FIGS / name
        assert src.exists(), f"missing figure {src}"
        shutil.copy2(src, OUT / "figures" / name)

    # Every \input target must exist in the project.
    for f in tex_files:
        for target in re.findall(r"\\input\{([^}]+)\}", f.read_text(encoding="utf-8")):
            assert (OUT / target).exists(), f"{f.name}: \\input{{{target}}} not found"

    (OUT / "README.md").write_text(README, encoding="utf-8")

    ZIP.unlink(missing_ok=True)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(OUT).as_posix())
    n = sum(1 for f in OUT.rglob("*") if f.is_file())
    print(f"wrote {n} files to {OUT.relative_to(ROOT)} ({len(figs)} figures) and {ZIP.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
