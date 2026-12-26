"""1) Energy of every couple of ions inside the clusters -> results/dimers_<which>.csv
2) Local models only: energy of the isolated ions with a TOTAL CHARGE OF ZERO, for the 60
   combinations -> results/zero_charge_<which>.csv
   If the interpretation of section 3.2 is right, for ions far apart:
   E_int(pair) = E(cation, q=0) + E(anion, q=0) - E(cation, q=+1) - E(anion, q=-1)

  venv  : python run_manybody_ml.py mace      venv_uma    : python run_manybody_ml.py uma
  venv_polar : ... polar                      venv_aimnet : ... aimnet
Needs clusters.json, cluster_common.py, manybody_common.py, run_clusters_ml.py (and what it uses).
"""
import os
os.environ["TORCHDYNAMO_DISABLE"] = "1"
import sys
import time

import numpy as np
import pandas as pd

from manybody_common import FACTORS, dimers, load, single_ions
from run_clusters_ml import get_models


def save(rows, name):
    pd.DataFrame(rows).to_csv(name + ".tmp", index=False)
    os.replace(name + ".tmp", name)


def dimer_energies(model, f, rows, out, t0):
    done, C = {(r["key"], r["model"]) for r in rows}, load()
    for name, s in C.items():
        if s["n"] == 1:
            continue
        c, a = single_ions(C[name[:-1] + "1"])
        try:
            ec, ea = f(c, 1, forces=False)[0], f(a, -1, forces=False)[0]
        except Exception as err:
            print(f"{model} {name}: FAILED ({str(err).splitlines()[0][:120]})", flush=True)
            continue
        for fac in FACTORS:
            for i, j, kind, q, at, gap in dimers(s, fac):
                key = f"{name}_x{fac:.2f}_{i}-{j}"
                if (key, model) in done:
                    continue
                try:
                    e = f(at, q, forces=False)[0] - {"CA": ec + ea, "CC": 2 * ec, "AA": 2 * ea}[kind]
                except Exception as err:
                    print(f"{model} {key}: FAILED ({str(err).splitlines()[0][:120]})", flush=True)
                    continue
                rows.append({"key": key, "model": model, "name": name, "factor": fac, "i": i, "j": j,
                             "kind": kind, "gap": gap, "E": e})
        save(rows, out)
        print(f"{model} {name}  ({time.time() - t0:.0f} s)", flush=True)


def zero_charge(model, f, rows):
    from il174_common import load_il174
    from sep60_names import NAMES
    S = {s["name"]: s for s in load_il174()}
    for n in NAMES:
        s = S[n]
        c, a = s["atoms"][s["idx_cat"]], s["atoms"][s["idx_an"]]
        u = a.get_center_of_mass() - c.get_center_of_mass()
        far = s["atoms"].copy()
        far.positions[s["idx_an"]] += 15.0 * u / np.linalg.norm(u)
        r = {"name": n, "model": model}
        for lab, at, q in (("pair_far", far, 0), ("cation_q1", c, 1), ("cation_q0", c, 0),
                           ("anion_q-1", a, -1), ("anion_q0", a, 0)):
            try:
                r[lab] = f(at, q, forces=False)[0]
            except Exception as err:        # UMA has no tabulated energy for some single atoms
                r[lab] = np.nan
                print(f"{model} {n} {lab}: {str(err).splitlines()[0][:100]}", flush=True)
        r["E_int_far"] = r["pair_far"] - r["cation_q1"] - r["anion_q-1"]
        r["E_int_predicted"] = r["cation_q0"] + r["anion_q0"] - r["cation_q1"] - r["anion_q-1"]
        rows.append(r)
    d = pd.DataFrame([r for r in rows if r["model"] == model])
    x = (d.E_int_far - d.E_int_predicted).abs()
    print(f"{model}: zero-charge test, {x.notna().sum()} combinations, largest difference "
          f"{x.max():.4f} kJ/mol", flush=True)


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else ""
    if which not in ("mace", "uma", "polar", "aimnet"):
        sys.exit("usage: python run_manybody_ml.py mace | uma | polar | aimnet")
    out, t0, zero = f"results/dimers_{which}.csv", time.time(), []
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
    for model, f in get_models(which).items():
        if which in ("mace", "uma"):
            zero_charge(model, f, zero)
            save(zero, f"results/zero_charge_{which}.csv")
        dimer_energies(model, f, rows, out, t0)
    print(f"FINISHED {which}", flush=True)


if __name__ == "__main__":
    main()
