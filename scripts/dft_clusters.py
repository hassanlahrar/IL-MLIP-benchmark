import os, sys, time
import cupy
import numpy as np, pandas as pd
from pyscf import gto
from gpu4pyscf import dft
from cluster_common import load, geometries

PART = int(sys.argv[1])
W = "/kaggle/working"
HA, BOHR = 2625.499639, 0.529177210903
MAX_HOURS = float(os.environ.get("MAX_HOURS", 8.3))
START = float(os.environ.get("T0", time.time()))
OUT, IONS = f"{W}/dft_clusters_part{PART}.csv", f"{W}/dft_cluster_ions_part{PART}.csv"
C = load(f"{W}/clusters.json")


def free():
    cupy.get_default_memory_pool().free_all_blocks()
    cupy.get_default_pinned_memory_pool().free_all_blocks()


def run(atoms, charge, grad=False, fit=True):
    """wB97M-V/def2-TZVPD, same settings as before. Returns energy (Ha), gradient or None."""
    mol = gto.M(atom=list(zip(atoms.get_chemical_symbols(), atoms.positions.tolist())),
                unit="Angstrom", basis="def2-tzvpd", charge=charge, spin=0, verbose=0)
    mf = dft.RKS(mol, xc="wb97m-v")
    if fit:
        mf = mf.density_fit()
    mf.nlc = "vv10"
    mf.grids.level = 3
    mf.nlcgrids.level = 1
    mf.conv_tol = 1e-9
    e = float(mf.kernel())
    if not mf.converged:
        raise RuntimeError("SCF not converged")
    g = None
    if grad:
        try:
            g = mf.nuc_grad_method().kernel()
            g = np.asarray(g.get() if hasattr(g, "get") else g)
        except Exception as err:
            print(f"   gradient failed: {str(err)[:100]}", flush=True)
    del mf
    free()
    return e, g


def read(f):
    return pd.read_csv(f).to_dict("records") if os.path.exists(f) else []


a = C["c1mim-cl-n1"]
t = time.time()
e = (run(a["atoms"], 0)[0] - sum(run(a["atoms"][i], q)[0] for i, q in a["ions"])) * HA
print(f"CHECK c1mim-cl-n1 = {e:.1f} kJ/mol  (about -410 expected, {time.time() - t:.0f} s)", flush=True)
if not -440 < e < -380:
    sys.exit("Unexpected value: stop")

rows, ions = read(OUT), {r["key"]: r["E_ions"] for r in read(IONS)}
done = {r["key"] for r in rows}
order = {"expand": 0, "pull": 1}
jobs = []
for name, s in C.items():
    for lab, kind, val, at in geometries(s):
        stage = {1: 0, 2: 1, 3: 2, 4: 4}[s["n"]] + (1 if kind == "pull" else 0)
        jobs.append((stage, -len(at), name, lab, kind, val, at))
jobs.sort(key=lambda j: j[:4])
# whole clusters stay on one GPU, so that the isolated ions are computed once
groups = sorted({j[2] for j in jobs}, key=lambda n: (C[n]["n"], -len(C[n]["atoms"]), n))
mine = [j for j in jobs if groups.index(j[2]) % 2 == PART]
for stage, _, name, lab, kind, val, at in mine:
    key = f"{name}_{lab}"
    if key in done:
        continue
    if time.time() - START > MAX_HOURS * 3600:
        print("Time limit reached", flush=True)
        break
    s, t = C[name], time.time()
    try:
        if name not in ions:
            ions[name] = sum(run(s["atoms"][i], q)[0] for i, q in s["ions"])
            pd.DataFrame([{"key": k, "E_ions": v} for k, v in ions.items()]).to_csv(IONS, index=False)
        # forces for the compact and moderately expanded clusters; n = 4 without density fitting (memory)
        e, g = run(at, 0, grad=(kind == "expand" and s["n"] <= 3 and val in (1.0, 1.5, 2.0)), fit=s["n"] < 4)
    except Exception as err:
        print(f"{key}: FAILED ({str(err)[:120]})", flush=True)
        free()
        continue
    r = {"key": key, "name": name, "n": s["n"], "kind": kind, "value": val,
         "wB97M-V": (e - ions[name]) * HA, "time_s": round(time.time() - t)}
    if g is not None:                       # net force on each ion, kJ/mol/Angstrom
        for k, (i, _) in enumerate(s["ions"]):
            for x, v in zip("xyz", -g[i].sum(0) * HA / BOHR):
                r[f"F{k}{x}"] = v
    rows.append(r)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"GPU{PART} {key:22s} E_int = {r['wB97M-V']:8.1f}  ({r['time_s']} s)  "
          f"[{len(rows)}/{len(mine)}]", flush=True)
print(f"GPU{PART} FINISHED", flush=True)
