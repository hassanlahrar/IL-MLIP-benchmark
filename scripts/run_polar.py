"""MACE-POLAR-1-M (explicit long-range electrostatics) on the same systems.

  venv_polar :  python run_polar.py test    -> 2 pairs, prints energies and time
                python run_polar.py il174   -> results/il174_polar.csv
                python run_polar.py diss    -> results/diss_polar.csv
Same definitions as run_ml_il174.py / run_ml_dissociation.py:
E_int = E(pair) - E(cation) - E(anion), frozen fragments, kJ/mol.
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
EV_TO_KJMOL = 96.48533212
MODEL = "MACE-POLAR-1-M"
CURVES = ["BMImCl", "BMImBF4", "BMImPF6", "BMImTFSI", "BMPyrTFSI"]
SHIFTS = sorted([-0.3, 0.0, 0.3, 0.6, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0,
                 2.5, 3.5, 5.0, 7.0, 12.0, 15.0])


def load_calc():
    from mace.calculators import mace_polar
    return mace_polar(model="polar-1-m", device="cpu", default_dtype="float64",
                      pbc_handling="auto")


def energy(calc, atoms, charge):
    a = atoms.copy()
    a.pbc = False
    a.info = {"charge": charge, "spin": 1, "external_field": [0.0, 0.0, 0.0]}
    a.calc = calc
    return a.get_potential_energy() * EV_TO_KJMOL


def e_int(calc, s):
    pair = energy(calc, s["atoms"], 0)
    cat = energy(calc, s["atoms"][s["idx_cat"]], 1)
    an = energy(calc, s["atoms"][s["idx_an"]], -1)
    return pair - cat - an, pair


def run_il174(calc, only=None):
    from il174_common import load_il174
    rows, t0 = [], time.time()
    for s in load_il174():
        if only and s["name"] not in only:
            continue
        t = time.time()
        try:
            a, b = e_int(calc, s)
        except Exception as err:
            print(f"  FAILED {s['name']}: {str(err).splitlines()[0][:120]}")
            a = b = float("nan")
        rows.append({"name": s["name"], "cation": s["cation"], "anion": s["anion"],
                     MODEL: a, MODEL + "|E_pair": b})
        if only:
            print(f"{s['name']}: E_int = {a:.1f} kJ/mol ({time.time() - t:.0f} s)")
        elif len(rows) % 20 == 0:
            print(f"  {len(rows)}/174, {time.time() - t0:.0f} s", flush=True)
            pd.DataFrame(rows).to_csv("results/il174_polar.csv", index=False)
    if not only:
        pd.DataFrame(rows).to_csv("results/il174_polar.csv", index=False)
        print(f"[done] {MODEL} in {time.time() - t0:.0f} s -> results/il174_polar.csv")


def run_diss(calc):
    from il_common import load_tartu
    systems = {s["name"]: s for s in load_tartu()}
    rows, t0 = [], time.time()
    for name in CURVES:
        a, n = systems[name]["pair"], systems[name]["n_cat"]
        frag = energy(calc, a[:n], 1) + energy(calc, a[n:], -1)
        axis = a[n:].get_center_of_mass() - a[:n].get_center_of_mass()
        d0 = np.linalg.norm(axis)
        for s in SHIFTS:
            b = a.copy()
            b.positions[n:] += axis / d0 * s
            ep = energy(calc, b, 0)
            rows.append({"key": f"{name}_{s:+.1f}", "name": name, "shift": s, "d_com": d0 + s,
                         "d_min": b.get_all_distances()[:n, n:].min(),
                         MODEL: ep - frag, MODEL + "|E_pair": ep})
        pd.DataFrame(rows).to_csv("results/diss_polar.csv", index=False)
        print(f"  {name} ok, {time.time() - t0:.0f} s", flush=True)
    print(f"[done] {MODEL} in {time.time() - t0:.0f} s -> results/diss_polar.csv")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    if mode not in ("test", "il174", "diss"):
        sys.exit("usage: python run_polar.py test | il174 | diss")
    os.makedirs("results", exist_ok=True)
    calc = load_calc()
    if mode == "test":
        run_il174(calc, only={"c1mim-cl-p1", "c1mim-bf4-p1"})
        print("wB97M-V: c1mim-bf4-p1 = -382.8, c1mim-cl-p1 = -415.6")
    elif mode == "il174":
        run_il174(calc)
    else:
        run_diss(calc)
