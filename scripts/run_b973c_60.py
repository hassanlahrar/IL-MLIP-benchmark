"""B97-3c charge of the separated ions for ALL 60 combinations of IL174.

In venv:  OMP_NUM_THREADS=4 python run_b973c_60.py     -> results/b973c_sep60.csv
+10 A for all pairs first, then +15 A. Restarting skips finished points.
Uses the functions of run_b973c.py (keep both files in the folder).
"""
import os

import pandas as pd
from ase import Atoms

from il174_common import load_il174
from run_b973c import curve
from sep60_names import NAMES

OUT = "results/b973c_sep60.csv"


def main():
    rows = pd.read_csv(OUT).to_dict("records") if os.path.exists(OUT) else []
    rows = [r for r in rows if r["converged"]]
    done = {(r["name"], r["xc"], r["shift"]) for r in rows}

    def save(row):
        rows.append(row)
        pd.DataFrame(rows).to_csv(OUT, index=False)

    systems = {s["name"]: s for s in load_il174()}
    for shift in (10.0, 15.0):
        for name in reversed(NAMES):               # lightest first
            s = systems[name]
            a = s["atoms"]
            order = list(s["idx_cat"]) + list(s["idx_an"])     # cation first
            b = Atoms(a.get_chemical_symbols(), positions=a.positions)[order]
            try:
                curve(name, b, len(s["idx_cat"]), "B97-3c", [shift], done, save)
            except Exception as err:
                print(f"{name} {shift:+.0f}: FAILED ({str(err)[:120]})", flush=True)
    print("FINISHED ->", OUT, flush=True)


if __name__ == "__main__":
    main()
