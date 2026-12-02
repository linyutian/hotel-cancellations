"""Turn the percent-format scripts in notebooks/src/ into notebooks (cells split on '# %%').
    python notebooks/src/build.py   then execute with nbconvert (see README)."""
import sys
from pathlib import Path

import nbformat

here = Path(__file__).parent
for src in sorted(here.glob("[0-9]*.py")):
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for chunk in src.read_text().split("# %%")[1:]:
        head, _, body = chunk.partition("\n")
        if "[markdown]" in head:
            md = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.strip().splitlines())
            nb.cells.append(nbformat.v4.new_markdown_cell(md))
        else:
            nb.cells.append(nbformat.v4.new_code_cell(body.strip()))
    nbformat.write(nb, here.parent / (src.stem + ".ipynb"))
    print("wrote", src.stem + ".ipynb")
