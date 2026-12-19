# builds notebooks 01 and 02 into notebooks_rebuilt/; the core module is embedded verbatim (single source of truth: src/fedleak_core.py)
import os, sys, importlib.util, nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
core = open(f"{ROOT}/src/fedleak_core.py").read()
for name, cellfile in (("01_data_prep", "nb01_cells.py"), ("02_clients_phi", "nb02_cells.py")):
    spec = importlib.util.spec_from_file_location(name, f"{ROOT}/build/{cellfile}")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    cells = []
    for kind, src in mod.CELLS:
        if kind == "markdown":
            cells.append(new_markdown_cell(src))
        else:
            cells.append(new_code_cell(core if src == "%%CORE%%" else src))
    nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                             "language_info": {"name": "python"}})
    os.makedirs(f"{ROOT}/notebooks_rebuilt", exist_ok=True)
    nbformat.write(nb, f"{ROOT}/notebooks_rebuilt/{name}.ipynb")
    print("wrote", name, len(cells), "cells")
