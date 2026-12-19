# builds notebook 06b; the core module is embedded verbatim (single source of truth: src/fedleak_core.py)
# usage: python build/build_nb0X.py [CORE_PATH] [OUT_DIR]   (defaults: src/fedleak_core.py, notebooks_rebuilt/)
import os, sys, importlib.util, nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
HERE = os.path.dirname(os.path.abspath(__file__))
CORE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "src", "fedleak_core.py")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(HERE), "notebooks_rebuilt")
os.makedirs(OUT, exist_ok=True)
core = open(CORE).read()
spec = importlib.util.spec_from_file_location("nb06b", os.path.join(HERE, "nb06b_cells.py"))
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
cells = [new_markdown_cell(src) if kind == "markdown" else new_code_cell(core if src == "%%CORE%%" else src)
         for kind, src in mod.CELLS]
nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                         "language_info": {"name": "python"}})
nbformat.write(nb, os.path.join(OUT, "06b_ablation_attacker.ipynb"))
print("wrote 06b_ablation_attacker.ipynb", len(cells), "cells, core", [l for l in core.splitlines() if l.startswith("CORE_VERSION")][0])
