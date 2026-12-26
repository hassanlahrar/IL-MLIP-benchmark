"""Groups of ions cut out of the liquids: energies, net forces and charges with the five models.
From ~/IL_benchmark:  venv/bin/python liquid/run_liquid_ml.py mace | uma | polar | aimnet
Writes results/liquid_<which>.csv."""
import os
import sys
import time
sys.path.insert(0, os.path.expanduser("~/IL_benchmark"))
os.environ["TORCHDYNAMO_DISABLE"] = "1"

import numpy as np
import pandas as pd

from cluster_common import load
from run_clusters_ml import get_models

which = sys.argv[1]
out = f"results/liquid_{which}.csv"
rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
done = {(r["key"], r["model"]) for r in rows}
C, t0 = load("liquid/liquid_clusters.json"), time.time()
for model, f in get_models(which).items():
    for n, (key, s) in enumerate(C.items()):
        if (key, model) in done:
            continue
        try:
            e, fo, c = f(s["atoms"], 0)
            e -= sum(f(s["atoms"][i], q, forces=False)[0] for i, q in s["ions"])
        except Exception as err:
            print(f"{model} {key}: FAILED ({str(err).splitlines()[0][:120]})", flush=True)
            continue
        r = {"key": key, "model": model, "liquid": key.split("-n")[0], "n": s["n"], "E_int": e}
        for k, (i, _) in enumerate(s["ions"]):
            r.update({f"F{k}{x}": v for x, v in zip("xyz", fo[i].sum(0))})
            if c is not None:
                r[f"q{k}"] = c[i].sum()
        rows.append(r)
        pd.DataFrame(rows).to_csv(out, index=False)
        if n % 10 == 0:
            print(f"{model} {n + 1}/{len(C)}  ({time.time() - t0:.0f} s)", flush=True)
print(f"FINISHED {which}", flush=True)
