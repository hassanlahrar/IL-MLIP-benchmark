"""AIMNet2 (explicit Coulomb between predicted charges + D3) on the same systems.

  venv_aimnet :  python run_aimnet.py test    -> 2 pairs, prints energies and time
                 python run_aimnet.py il174   -> results/il174_aimnet.csv
                 python run_aimnet.py diss    -> results/diss_aimnet.csv

Two models: AIMNet2      (trained on wB97M-D3, closest to our wB97M-V reference)
            AIMNet2-2025 (trained on B97-3c, extra noncovalent data; Nayal et al. 2026)
Coulomb method "simple" = all atom pairs, no cutoff (isolated molecules).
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
MODELS = {"AIMNet2": "aimnet2", "AIMNet2-2025": "aimnet2-2025"}
CURVES = ["BMImCl", "BMImBF4", "BMImPF6", "BMImTFSI", "BMPyrTFSI"]
SHIFTS = sorted([-0.3, 0.0, 0.3, 0.6, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0,
                 2.5, 3.5, 5.0, 7.0, 12.0, 15.0])


def load_calc(alias):
    from aimnet.calculators import AIMNet2Calculator
    calc = AIMNet2Calculator(alias, device="cpu")
    calc.set_lrcoulomb_method("simple")
    return calc


def energy(calc, atoms, charge):
    out = calc({"coord": atoms.positions.tolist(), "numbers": atoms.numbers.tolist(),
                "charge": float(charge)})
    return float(np.ravel(out["energy"].detach().cpu().numpy())[0]) * EV_TO_KJMOL


def run_il174(only=None):
    from il174_common import load_il174
    systems = [s for s in load_il174() if not only or s["name"] in only]
    df = pd.DataFrame([{k: s[k] for k in ("name", "cation", "anion")} for s in systems])
    for model, alias in MODELS.items():
        calc, t0 = load_calc(alias), time.time()
        eint, epair = [], []
        for s in systems:
            try:
                a = s["atoms"]
                p = energy(calc, a, 0)
                e = p - energy(calc, a[s["idx_cat"]], 1) - energy(calc, a[s["idx_an"]], -1)
            except Exception as err:
                print(f"  {model} FAILED {s['name']}: {str(err).splitlines()[0][:120]}")
                e = p = float("nan")
            eint.append(e)
            epair.append(p)
            if only:
                print(f"{model:13s} {s['name']}: E_int = {e:.1f} kJ/mol")
        df[model], df[model + "|E_pair"] = eint, epair
        if not only:
            df.to_csv("results/il174_aimnet.csv", index=False)
            print(f"[done] {model} in {time.time() - t0:.0f} s -> results/il174_aimnet.csv", flush=True)


def run_diss():
    from il_common import load_tartu
    systems = {s["name"]: s for s in load_tartu()}
    rows, geoms = [], []
    for name in CURVES:
        a, n = systems[name]["pair"], systems[name]["n_cat"]
        axis = a[n:].get_center_of_mass() - a[:n].get_center_of_mass()
        d0 = np.linalg.norm(axis)
        for s in SHIFTS:
            b = a.copy()
            b.positions[n:] += axis / d0 * s
            rows.append({"key": f"{name}_{s:+.1f}", "name": name, "shift": s, "d_com": d0 + s,
                         "d_min": b.get_all_distances()[:n, n:].min()})
            geoms.append(b)
    df = pd.DataFrame(rows)
    for model, alias in MODELS.items():
        calc, t0 = load_calc(alias), time.time()
        frag = {}
        for name in CURVES:
            a, n = systems[name]["pair"], systems[name]["n_cat"]
            frag[name] = energy(calc, a[:n], 1) + energy(calc, a[n:], -1)
        ep = np.array([energy(calc, b, 0) for b in geoms])
        df[model] = ep - df["name"].map(frag).to_numpy()
        df[model + "|E_pair"] = ep
        df.to_csv("results/diss_aimnet.csv", index=False)
        print(f"[done] {model} in {time.time() - t0:.0f} s -> results/diss_aimnet.csv", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    if mode not in ("test", "il174", "diss"):
        sys.exit("usage: python run_aimnet.py test | il174 | diss")
    os.makedirs("results", exist_ok=True)
    if mode == "test":
        run_il174(only={"c1mim-cl-p1", "c1mim-bf4-p1"})
        print("wB97M-V      : c1mim-bf4-p1 = -382.8, c1mim-cl-p1 = -415.6")
    elif mode == "il174":
        run_il174()
    else:
        run_diss()
