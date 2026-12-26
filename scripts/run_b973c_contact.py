"""B97-3c interaction energies at contact: is the error of AIMNet2-2025 due to the model, or to
the functional it was trained on?

In venv, from ~/IL_benchmark (first: venv/bin/pip install --no-deps pyscf-dispersion):
  OMP_NUM_THREADS=4 nohup venv/bin/python run_b973c_contact.py > b973c_contact.log 2>&1 &

  1) the 174 ion pairs of IL174                       -> results/b973c_il174.csv
  2) the compact clusters of one and two ion pairs
     (factors 1 and 1.25, 12 combinations)            -> results/b973c_clusters.csv
Full B97-3c energy = GGA part + D3(BJ) with three-body term + short-range bond correction (SRB).
Restarting skips the finished systems.
"""
import os
import sys
import time

import pandas as pd
from pyscf import dft, gto, lib

try:
    from pyscf.dispersion.dftd3 import DFTD3Dispersion
    from pyscf.dispersion.gcp import GCP
except ImportError:
    sys.exit("Missing package. Run:  venv/bin/pip install --no-deps pyscf-dispersion")

HA = 2625.499639
lib.num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))


def scf(mol, **kw):
    mf = dft.RKS(mol).density_fit()
    mf.xc = "327"                              # GGA_XC_B97_3C of libxc, nothing added by PySCF
    mf.nlc, mf.disp = 0, False
    mf.grids.level, mf.conv_tol, mf.max_cycle = 3, 1e-8, 150
    for k, v in kw.items():
        setattr(mf, k, v)
    mf.kernel()
    return mf


def energy(atoms, charge):
    """GGA, D3 and SRB parts (hartree)."""
    mol = gto.M(atom=list(zip(atoms.get_chemical_symbols(), atoms.positions.tolist())), unit="Angstrom",
                basis="def2-mtzvp", charge=charge, spin=0, verbose=0, max_memory=4000)
    mf = scf(mol)
    if not mf.converged:
        mf = scf(mol, damp=0.5, diis_start_cycle=10, level_shift=0.3, max_cycle=400)
    if not mf.converged:
        raise RuntimeError("SCF not converged")
    d3 = float(DFTD3Dispersion(mol, xc="b97-3c", version="d3bj", atm=True).get_dispersion()["energy"])
    srb = float(GCP(mol, method="b973c").get_counterpoise()["energy"])
    return mf.e_tot, d3, srb


def interaction(atoms, ions, cache=None, tag=""):
    """ions: list of (indices, charge). Returns the interaction energy and its parts (kJ/mol)."""
    full, parts = energy(atoms, 0), [0.0, 0.0, 0.0]
    for idx, q in ions:
        e = cache.get((tag, q)) if cache is not None else None
        if e is None:
            e = energy(atoms[idx], q)
            if cache is not None:              # clusters: the ions are rigid, one calculation each
                cache[(tag, q)] = e
        parts = [a + b for a, b in zip(parts, e)]
    gga, d3, srb = [(a - b) * HA for a, b in zip(full, parts)]
    return {"B97-3c": gga + d3 + srb, "GGA": gga, "D3": d3, "SRB": srb}


def loop(jobs, out):
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
    done = {r["key"] for r in rows}
    for key, info, args in jobs:
        if key in done:
            continue
        t = time.time()
        try:
            r = interaction(*args)
        except Exception as err:
            print(f"{key}: FAILED ({str(err)[:120]})", flush=True)
            continue
        rows.append({"key": key, **info, **r, "time_s": round(time.time() - t)})
        pd.DataFrame(rows).to_csv(out + ".tmp", index=False)
        os.replace(out + ".tmp", out)
        print(f"{key:20s} B97-3c = {r['B97-3c']:8.1f} kJ/mol   (GGA {r['GGA']:.1f}, D3 {r['D3']:.1f}, "
              f"SRB {r['SRB']:.1f})   {rows[-1]['time_s']} s   [{len(rows)}/{len(jobs)}]", flush=True)


def main():
    from il174_common import load_il174
    S = sorted(load_il174(), key=lambda s: (not s["name"].endswith("-p1"), len(s["atoms"])))
    loop([(s["name"], {"cation": s["cation"], "anion": s["anion"]},
           (s["atoms"], [(s["idx_cat"], 1), (s["idx_an"], -1)])) for s in S], "results/b973c_il174.csv")

    from cluster_common import expand, load
    C, cache = load(), {}
    J = [(f"{n}_x{f:.2f}", {"name": n, "n": s["n"], "factor": f}, (expand(s, f), s["ions"], cache, n[:-3]))
         for f in (1.0, 1.25) for n, s in sorted(C.items(), key=lambda x: len(x[1]["atoms"])) if s["n"] < 3]
    loop(J, "results/b973c_clusters.csv")
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
