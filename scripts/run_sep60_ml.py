"""Separation of the ions for ALL 60 cation-anion combinations of IL174 (ML models).

  venv        :  python run_sep60_ml.py mace      -> results/sep60_mace.csv   (MACE-OMol)
  venv_uma    :  python run_sep60_ml.py uma       -> results/sep60_uma.csv
  venv_polar  :  python run_sep60_ml.py polar     -> results/sep60_polar.csv
  venv_aimnet :  python run_sep60_ml.py aimnet    -> results/sep60_aimnet.csv

Same rigid shifts as the DFT run on Kaggle. Columns: <model> = E_int (kJ/mol) and, when the
model predicts charges, <model>|q_anion (e) and <model>|q_total (must be 0).
Saved after each pair; restarting skips finished pairs.
"""
import os
os.environ["TORCHDYNAMO_DISABLE"] = "1"
import sys
import time
import warnings

import numpy as np
import pandas as pd

from il174_common import load_il174
from sep60_names import NAMES

warnings.filterwarnings("ignore")
KJ = 96.48533212
SHIFTS = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0]


def ase_model(calc):
    def f(atoms, q):
        a = atoms.copy()
        a.info.update({"charge": q, "spin": 1})
        a.calc = calc
        return a.get_potential_energy() * KJ, None
    return f


def get_models(which):
    """{model name: function(atoms, charge) -> (energy kJ/mol, atomic charges or None)}"""
    if which == "mace":
        from run_ml_il174 import models_mace
        return {"MACE-OMol-0": ase_model(models_mace()["MACE-OMol-0"][0]())}
    if which == "uma":
        from run_ml_il174 import models_uma
        return {k: ase_model(v[0]()) for k, v in models_uma().items()}
    if which == "polar":
        from run_polar import load_calc, MODEL
        calc = load_calc()

        def polar(atoms, q):
            a = atoms.copy()
            a.pbc = False
            a.info = {"charge": q, "spin": 1, "external_field": [0.0, 0.0, 0.0]}
            a.calc = calc
            e = a.get_potential_energy() * KJ
            return e, np.asarray(calc.results["density_coefficients"]).reshape(len(a), -1)[:, 0]
        return {MODEL: polar}
    from run_aimnet import load_calc, MODELS

    def make(alias):
        calc = load_calc(alias)

        def aimnet(atoms, q):
            o = calc({"coord": atoms.positions.tolist(), "numbers": atoms.numbers.tolist(),
                      "charge": float(q)})
            return (float(np.ravel(o["energy"].detach().cpu().numpy())[0]) * KJ,
                    np.ravel(o["charges"].detach().cpu().numpy())[:len(atoms)])
        return aimnet
    return {k: make(v) for k, v in MODELS.items()}


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else ""
    if which not in ("mace", "uma", "polar", "aimnet"):
        sys.exit("usage: python run_sep60_ml.py mace | uma | polar | aimnet")
    out = f"results/sep60_{which}.csv"
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
    done = {r["name"] for r in rows}
    systems = {s["name"]: s for s in load_il174()}
    assert len(NAMES) == 60 and all(n in systems for n in NAMES)
    models = get_models(which)
    t0 = time.time()
    for i, name in enumerate(NAMES, 1):
        if name in done:
            continue
        s = systems[name]
        a, ic, ia = s["atoms"], s["idx_cat"], s["idx_an"]
        axis = a[ia].get_center_of_mass() - a[ic].get_center_of_mass()
        d0 = np.linalg.norm(axis)
        new = []
        for sh in SHIFTS:
            b = a.copy()
            b.positions[ia] += axis / d0 * sh
            dmin = np.linalg.norm(b.positions[ic][:, None] - b.positions[ia][None], axis=-1).min()
            new.append(({"key": f"{name}_{sh:+.1f}", "name": name, "cation": s["cation"],
                         "anion": s["anion"], "shift": sh, "d_com": d0 + sh, "d_min": dmin}, b))
        try:
            for model, f in models.items():
                ions = f(a[ic], 1)[0] + f(a[ia], -1)[0]
                for row, b in new:
                    e, q = f(b, 0)
                    row[model] = e - ions
                    if q is not None:
                        row[model + "|q_anion"], row[model + "|q_total"] = q[ia].sum(), q.sum()
        except Exception as err:
            print(f"{name}: FAILED ({str(err).splitlines()[0][:120]})", flush=True)
            continue
        rows += [r for r, _ in new]
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"{which} {i}/60 {name}  ({time.time() - t0:.0f} s)", flush=True)
    print(f"FINISHED {which} -> {out}", flush=True)


if __name__ == "__main__":
    main()
