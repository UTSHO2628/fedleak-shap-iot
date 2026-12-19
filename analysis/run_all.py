"""Run every analysis script in order, then compare the rebuilt tables with the frozen ones in results/.

usage: python analysis/run_all.py            (about 5 to 10 minutes on a laptop CPU)
Each script reads the Kaggle output zips in kaggle_outputs/ and writes to analysis/output/.
The comparison checks every CSV table in results/ against its rebuilt copy (same rows and columns,
numbers equal to 1e-9 relative tolerance) and lists the figures that were redrawn.
"""
import glob
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
STEPS = ["step2_nb01_nb02.py", "step3_nb03.py", "step4_nb04.py", "step4_nb04_figures.py", "step5_nb05.py", "step6_nb06.py"]


def same_table(a, b):
    if list(a.columns) != list(b.columns) or a.shape != b.shape:
        return False
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            if not np.allclose(x.to_numpy(float), y.to_numpy(float), rtol=1e-9, atol=1e-12, equal_nan=True):
                return False
        elif not (x.astype(str).fillna("") == y.astype(str).fillna("")).all():
            return False
    return True


def main():
    for s in STEPS:
        print(f"== {s}", flush=True)
        r = subprocess.run([sys.executable, os.path.join(HERE, s)], capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-4000:])
            sys.exit(f"{s} failed")
        print("   ok")
    print("\n== tables: results/ vs analysis/output/")
    bad = 0
    for f in sorted(glob.glob(os.path.join(REPO, "results", "**", "*.csv"), recursive=True)):
        rel = os.path.relpath(f, os.path.join(REPO, "results"))
        g = os.path.join(HERE, "output", rel)
        ok = os.path.exists(g) and same_table(pd.read_csv(f), pd.read_csv(g))
        bad += not ok
        print(("   same      " if ok else "   DIFFERENT ") + rel)
    figs = sorted(glob.glob(os.path.join(HERE, "output", "**", "*.png"), recursive=True))
    print(f"\n== {len(figs)} figures redrawn in analysis/output/ (compare by eye with results/)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
