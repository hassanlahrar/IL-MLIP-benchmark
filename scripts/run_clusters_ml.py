"""Ion clusters with the five ML potentials: energies, net force and charge of each ion.

  venv  : python run_clusters_ml.py mace      venv_uma    : python run_clusters_ml.py uma
  venv_polar : ... polar                      venv_aimnet : ... aimnet
Writes results/clusters_<which>.csv. Needs clusters.json, cluster_common.py, run_ml_il174.py,
run_polar.py and run_aimnet.py. Units: kJ/mol, kJ/mol/Angstrom, e.
"""
import os
os.environ["TORCHDYNAMO_DISABLE"] = "1"
import sys
import time
import warnings

import numpy as np
import pandas as pd

from cluster_common import geometries, load

warnings.filterwarnings("ignore")
KJ = 96.48533212


def ase_model(calc, extra=None, charges=False):
    def f(atoms, q, forces=True):
        a = atoms.copy()
        a.pbc = False
        a.info.update({"charge": q, "spin": 1, **(extra or {})})
        a.calc = calc
        e = a.get_potential_energy() * KJ
        fo = a.get_forces() * KJ if forces else None
        c = np.asarray(calc.results["density_coefficients"]).reshape(len(a), -1)[:, 0] if charges else None
        return e, fo, c
    return f


def get_models(which):
    if which == "mace":
        from run_ml_il174 import models_mace
        return {"MACE-OMol-0": ase_model(models_mace()["MACE-OMol-0"][0]())}
    if which == "uma":
        from run_ml_il174 import models_uma
        return {k: ase_model(v[0]()) for k, v in models_uma().items()}
    if which == "polar":
        from run_polar import load_calc, MODEL
        return {MODEL: ase_model(load_calc(), {"external_field": [0.0, 0.0, 0.0]}, True)}
    from run_aimnet import load_calc, MODELS

    def make(alias):
        calc = load_calc(alias)

        def f(atoms, q, forces=True):
            o = calc({"coord": atoms.positions.tolist(), "numbers": atoms.numbers.tolist(),
                      "charge": float(q)}, forces=forces)
            get = lambda k: o[k].detach().cpu().numpy()
            return (float(np.ravel(get("energy"))[0]) * KJ,
                    get("forces").reshape(-1, 3)[:len(atoms)] * KJ if forces else None,
                    np.ravel(get("charges"))[:len(atoms)])
        return f
    return {k: make(v) for k, v in MODELS.items()}


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else ""
    if which not in ("mace", "uma", "polar", "aimnet"):
        sys.exit("usage: python run_clusters_ml.py mace | uma | polar | aimnet")
    out = f"results/clusters_{which}.csv"
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
    done = {(r["key"], r["model"]) for r in rows}
    clusters, t0 = load(), time.time()
    for model, f in get_models(which).items():
        for name, s in clusters.items():
            geo = [g for g in geometries(s) if (f"{name}_{g[0]}", model) not in done]
            if not geo:
                continue
            try:
                ions = sum(f(s["atoms"][i], q, forces=False)[0] for i, q in s["ions"])
                for lab, kind, val, at in geo:
                    e, fo, c = f(at, 0)
                    r = {"key": f"{name}_{lab}", "model": model, "name": name, "n": s["n"],
                         "kind": kind, "value": val, "E_int": e - ions}
                    for k, (i, _) in enumerate(s["ions"]):
                        r.update({f"F{k}{x}": v for x, v in zip("xyz", fo[i].sum(0))})
                        if c is not None:
                            r[f"q{k}"] = c[i].sum()
                    rows.append(r)
            except Exception as err:
                print(f"{model} {name}: FAILED ({str(err).splitlines()[0][:120]})", flush=True)
                continue
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"{model} {name}  ({time.time() - t0:.0f} s)", flush=True)
    print(f"FINISHED {which} -> {out}", flush=True)


if __name__ == "__main__":
    main()
