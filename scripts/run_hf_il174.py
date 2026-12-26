"""Counterpoise-corrected HF interaction energies for IL174, to complete the
CCSD(T)/CBS references:  E_int(total) = E_int(HF, CP) + E_corr(CCSD(T)/CBS, Table S1).

Run in venv:  OMP_NUM_THREADS=4 nohup python run_hf_il174.py > hf.log 2>&1 &
Options:      BASIS=aug-cc-pvqz python run_hf_il174.py c1mim-cl-p1   (one pair, other basis)
Writes results/il174_hf_<basis>.csv after each pair; restarting skips finished pairs.
"""
import os
import sys
import time

import pandas as pd
from pyscf import gto, lib, scf

from il174_common import load_il174

HARTREE_TO_KJMOL = 2625.499639
BASIS = os.environ.get("BASIS", "aug-cc-pvtz")
OUT = f"results/il174_hf_{BASIS}.csv"
lib.num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
MAX_MEMORY_MB = 4000


def hf_energy(atoms, real_idx, charge):
    """HF energy of the atoms in real_idx, all other atoms as ghosts (full dimer basis)."""
    real = set(int(i) for i in real_idx)
    geom = []
    for i, (s, p) in enumerate(zip(atoms.get_chemical_symbols(), atoms.positions)):
        geom.append((s if i in real else f"ghost-{s}", p))
    mol = gto.M(atom=geom, unit="Angstrom", basis=BASIS, charge=charge, spin=0,
                verbose=0, max_memory=MAX_MEMORY_MB)
    mf = scf.RHF(mol).density_fit()
    mf.conv_tol = 1e-9
    e = mf.kernel()
    if not mf.converged:
        raise RuntimeError("SCF not converged")
    return e


def main():
    os.makedirs("results", exist_ok=True)
    systems = load_il174()
    if sys.argv[1:]:
        systems = [s for s in systems if s["name"] in sys.argv[1:]]
    # one conformer per IL first (p1), then the others: useful results early
    systems.sort(key=lambda s: (not s["name"].endswith("-p1"), s["name"]))

    done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame(columns=["name"])
    for s in systems:
        if s["name"] in set(done["name"]):
            continue
        t0 = time.time()
        a, ic, ia = s["atoms"], s["idx_cat"], s["idx_an"]
        try:
            e_pair = hf_energy(a, range(len(a)), 0)
            e_cat = hf_energy(a, ic, +1)      # cation in dimer basis (anion = ghosts)
            e_an = hf_energy(a, ia, -1)       # anion in dimer basis (cation = ghosts)
        except Exception as err:
            print(f"{s['name']}: FAILED ({err})", flush=True)
            continue
        e_hf = (e_pair - e_cat - e_an) * HARTREE_TO_KJMOL
        e_tot = e_hf + s["E_corr"] if s["E_corr"] is not None else float("nan")
        row = {"name": s["name"], "cation": s["cation"], "anion": s["anion"],
               "E_HF_CP": e_hf, "E_corr_CCSDT_CBS": s["E_corr"],
               "E_int_CCSDT_CBS": e_tot, "time_s": round(time.time() - t0)}
        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
        done.to_csv(OUT, index=False)
        print(f"{s['name']:16s} HF = {e_hf:8.1f}  corr = {s['E_corr']}  "
              f"total = {e_tot:8.1f}  ({row['time_s']} s)", flush=True)


if __name__ == "__main__":
    main()
