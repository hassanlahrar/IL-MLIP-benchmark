import os, sys, time
import cupy
import pandas as pd
from pyscf import gto
from gpu4pyscf import dft
from manybody_common import dimers, load, single_ions

HA = 2625.499639
OUT, IONS = "dft_dimers.csv", "dft_dimer_ions.csv"
C = load("clusters.json")


def run(atoms, charge):
    """wB97M-V/def2-TZVPD, same settings as for the clusters (Ha)."""
    mol = gto.M(atom=list(zip(atoms.get_chemical_symbols(), atoms.positions.tolist())),
                unit="Angstrom", basis="def2-tzvpd", charge=charge, spin=0, verbose=0)
    mf = dft.RKS(mol, xc="wb97m-v").density_fit()
    mf.nlc = "vv10"
    mf.grids.level = 3
    mf.nlcgrids.level = 1
    mf.conv_tol = 1e-9
    e = float(mf.kernel())
    ok = mf.converged
    del mf
    cupy.get_default_memory_pool().free_all_blocks()
    if not ok:
        raise RuntimeError("SCF not converged")
    return e


def save(rows, name):                       # never leaves a half-written file
    pd.DataFrame(rows).to_csv(name + ".tmp", index=False)
    os.replace(name + ".tmp", name)


def read(name):
    return pd.read_csv(name).to_dict("records") if os.path.exists(name) else []


rows, ions = read(OUT), {r["comb"]: (r["E_cation"], r["E_anion"]) for r in read(IONS)}
done = {r["key"] for r in rows}


def ion_energies(comb):
    if comb not in ions:
        c, a = single_ions(C[comb + "-n1"])
        ions[comb] = (run(c, 1), run(a, -1))
        save([{"comb": k, "E_cation": v[0], "E_anion": v[1]} for k, v in ions.items()], IONS)
    return ions[comb]


t = time.time()
s = C["c1mim-cl-n1"]
e = (run(s["atoms"], 0) - sum(ion_energies("c1mim-cl"))) * HA
print(f"CHECK c1mim-cl-n1 = {e:.1f} kJ/mol  (-396.7 expected, {time.time() - t:.0f} s)", flush=True)
if abs(e + 396.7) > 0.5:
    sys.exit("Unexpected value: stop")

# most useful first: 2 pairs x2 (large errors), 2 pairs x1, 3 pairs x2, 2 pairs x3, then the rest
size = lambda n: len(C[n]["atoms"])
two = sorted([n for n in C if n.endswith("-n2")], key=size)
three = ["c1mim-cl-n3", "c1mpyr-cl-n3"]
plan = [(n, 2.0) for n in two] + [(n, 1.0) for n in two] + [(n, 2.0) for n in three]
plan += [(n, 3.0) for n in two] + [(n, 1.0) for n in three] + [(n, 1.5) for n in two]
jobs = [(n, f, d) for n, f in plan for d in dimers(C[n], f)]
print(f"{len(jobs)} dimers, {len(done)} already done", flush=True)
for name, fac, (a, b, kind, q, at, gap) in jobs:
    key = f"{name}_x{fac:.2f}_{a}-{b}"
    if key in done:
        continue
    t, comb = time.time(), name[:-3]
    try:
        ec, ea = ion_energies(comb)
        e2 = (run(at, q) - {"CA": ec + ea, "CC": 2 * ec, "AA": 2 * ea}[kind]) * HA
    except Exception as err:
        print(f"{key}: FAILED ({str(err)[:120]})", flush=True)
        cupy.get_default_memory_pool().free_all_blocks()
        continue
    rows.append({"key": key, "name": name, "factor": fac, "i": a, "j": b, "kind": kind, "gap": gap,
                 "wB97M-V": e2, "time_s": round(time.time() - t)})
    save(rows, OUT)
    print(f"{key:26s} {kind}  gap {gap:5.2f} A  E = {e2:8.1f} kJ/mol  ({rows[-1]['time_s']} s)  "
          f"[{len(rows)}/{len(jobs)}]", flush=True)
print("FINISHED", flush=True)
