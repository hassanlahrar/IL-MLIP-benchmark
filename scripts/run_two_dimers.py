"""The two ion dimers missing at x3 (c1mpyr-mes, two pairs), wB97M-V/def2-TZVPD on the CPU.
From ~/IL_benchmark:
  OMP_NUM_THREADS=4 nohup venv/bin/python -u run_two_dimers.py > two_dimers.log 2>&1 &
Writes results/dft_dimers_2.csv. Restarting skips what is finished."""
import json
import os
import time

import pandas as pd
from pyscf import dft, gto, lib

from cluster_common import load
from manybody_common import dimers, single_ions

HA, OUT, TMP = 2625.499639, "results/dft_dimers_2.csv", "results/two_dimers_energies.json"
BASIS = os.environ.get("BASIS", "def2-tzvpd")
lib.num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
path = next(p for p in ("clusters.json", "clusters/clusters.json", "results/clusters.json") if os.path.exists(p))
C = load(path)
E = json.load(open(TMP)) if os.path.exists(TMP) else {}


def run(label, atoms, charge, gpu=None):
    """Total energy (hartree), same settings as on the GPU."""
    if label not in E:
        t = time.time()
        print(f"{label} ...", flush=True)
        mol = gto.M(atom=list(zip(atoms.get_chemical_symbols(), atoms.positions.tolist())),
                    unit="Angstrom", basis=BASIS, charge=charge, spin=0, verbose=0, max_memory=9000)
        mf = dft.RKS(mol, xc="wb97m-v").density_fit()
        mf.nlc, mf.grids.level, mf.nlcgrids.level, mf.conv_tol = "vv10", 3, 1, 1e-9
        mf.callback = lambda v: print(f"   cycle {v['cycle'] + 1:2d}  {v['e_tot']:.7f}  "
                                      f"{(time.time() - t) / 60:.1f} min", flush=True)
        e = float(mf.kernel())
        if not mf.converged:
            raise SystemExit(f"{label}: SCF not converged")
        E[label] = e
        json.dump(E, open(TMP, "w"))
    if gpu is not None:
        print(f"{label}: {E[label]:.6f}   difference with the GPU {(E[label] - gpu) * HA:+.3f} kJ/mol", flush=True)
    return E[label]


name = "c1mpyr-mes-n2"
c, a = single_ions(C["c1mpyr-mes-n1"])
ea = run("anion", a, -1, gpu=-663.8798844492035)
ec = run("cation", c, 1, gpu=-291.5287264000956)
rows = []
for i, j, kind, q, at, gap in dimers(C[name], 3.0):
    if (i, j) not in ((2, 3), (1, 3)):
        continue
    e = (run(f"{i}-{j}", at, q) - {"CA": ec + ea, "AA": 2 * ea}[kind]) * HA
    rows.append({"key": f"{name}_x3.00_{i}-{j}", "name": name, "factor": 3.0, "i": i, "j": j,
                 "kind": kind, "gap": gap, "wB97M-V": e, "time_s": 0})
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"{rows[-1]['key']}  {kind}  gap {gap:.2f} A  E = {e:.1f} kJ/mol", flush=True)
print("FINISHED", flush=True)
