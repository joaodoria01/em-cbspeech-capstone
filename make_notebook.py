"""Turns the '# %%' cell script capstone_cbspeech.py into the notebook capstone_cbspeech.ipynb."""
import nbformat as nbf, re
cells = []
for chunk in re.split(r"(?m)^# %%", open("capstone_cbspeech.py").read())[1:]:
    chunk = chunk.strip()
    if chunk.startswith("[markdown]"):
        body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in chunk.split("\n")[1:])
        cells.append(nbf.v4.new_markdown_cell(body.strip()))
    else:
        cells.append(nbf.v4.new_code_cell(chunk))
nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "capstone_cbspeech.ipynb"); print("wrote capstone_cbspeech.ipynb", len(cells), "cells")
