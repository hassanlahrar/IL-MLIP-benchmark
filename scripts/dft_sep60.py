import glob, os, sys, time
import cupy
import numpy as np, pandas as pd
from ase.io import read
from ase.neighborlist import natural_cutoffs, NeighborList
from scipy.sparse.csgraph import connected_components
from pyscf import gto
from gpu4pyscf import dft

PART = int(sys.argv[1])                       # 0 or 1: one process per GPU
W = "/kaggle/working"
GEO = W + "/group-wiki/Databases/IL174/geometries"
HA = 2625.499639
MAX_HOURS = 11.0                              # stop cleanly before the 12 h limit
START = time.time()
SHIFTS = [6.0, 10.0, 8.0, 4.0, 2.0, 3.0, 1.0] # most useful first (0 A is already done)
ANION = {"bf4": "BF4", "br": "Br", "cl": "Cl", "dca": "C2N3", "mes": "CH3O3S",
         "ntf2": "C2F6NO4S2", "pf6": "F6P", "tos": "C7H7O3S"}
# all 60 combinations of IL174, most strongly bound conformation of each, heaviest first
NAMES = """
c3mpyr-ntf2-p1 c2mpyr-ntf2-p1 c2mim-ntf2-p1 c3mpyr-tos-p1 c4mim-tos-p1 c1mim-ntf2-p1
c1mpyr-ntf2-p1 c3mim-tos-p1 c2mpyr-tos-p1 c2mim-tos-p1 c1mpyr-tos-p1 c4mpyr-pf6-p1
c4mpyr-mes-p1 c1mim-tos-p1 c4mpyr-dca-p5 c4mim-pf6-p1 c3mpyr-pf6-p1 c3mpyr-mes-p1
c4mpyr-bf4-p1 c4mim-mes-p1 c3mpyr-dca-p5 c4mim-dca-p2 c4mim-bf4-p1 c3mim-pf6-p2 c4mpyr-br-p1
c2mpyr-pf6-p1 c4mpyr-cl-p1 c3mpyr-bf4-p1 c2mpyr-mes-p1 c3mim-dca-p4 c3mim-mes-p1
c2mpyr-dca-p3 c2mim-pf6-p1 c3mim-bf4-p1 c2mpyr-bf4-p1 c1mpyr-mes-p1 c1mpyr-pf6-p1
c4mim-br-p4 c2mim-mes-p1 c3mpyr-br-p1 c3mpyr-cl-p1 c2mim-dca-p3 c1mpyr-dca-p2 c4mim-cl-p4
c1mim-mes-p1 c2mim-bf4-p1 c1mim-pf6-p1 c1mpyr-bf4-p1 c3mim-br-p4 c2mpyr-br-p1 c2mpyr-cl-p1
c3mim-cl-p4 c1mim-dca-p1 c1mim-bf4-p1 c2mim-br-p4 c1mpyr-br-p1 c2mim-cl-p4 c1mpyr-cl-p1
c1mim-br-p1 c1mim-cl-p1
""".split()[PART::2]


def energy(atoms, charge):
    """wB97M-V/def2-TZVPD, same settings as before."""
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


def split(a, key):
    nl = NeighborList(natural_cutoffs(a), self_interaction=False, bothways=True)
    nl.update(a)
    n, lab = connected_components(nl.get_connectivity_matrix(sparse=True))
    for k in range(n):
        idx = np.where(lab == k)[0]
        if a[idx].get_chemical_formula() == ANION[key]:
            return np.setdiff1d(np.arange(len(a)), idx), idx
    raise ValueError("anion not found")


def load(name):
    a = read(f"{GEO}/{name}.xyz", format="xyz")
    ic, ia = split(a, name.split("-")[1])
    return a, ic, ia


def previous(prefix):
    """Rows of this session, or of an earlier version attached as input."""
    rows = {}
    files = glob.glob(f"/kaggle/input/**/{prefix}_part*.csv", recursive=True)
    for f in files + glob.glob(f"{W}/{prefix}_part{PART}.csv"):
        for r in pd.read_csv(f).to_dict("records"):
            rows[r["key"]] = r
    return rows


def save(rows, prefix):
    pd.DataFrame(list(rows.values())).to_csv(f"{W}/{prefix}_part{PART}.csv", index=False)


a, ic, ia = load("c1mim-cl-p1")
e = (energy(a, 0) - energy(a[ic], 1) - energy(a[ia], -1)) * HA
print(f"CHECK c1mim-cl-p1 = {e:.1f}  (before: -415.6)", flush=True)
if abs(e + 415.63) > 0.5:
    sys.exit("Different from the earlier value: stop")

rows, ions = previous("dft_sep60"), previous("ions_sep60")
total = len(NAMES) * len(SHIFTS)
for s in SHIFTS:
    for name in NAMES:
        key = f"{name}_{s:+.1f}"
        if key in rows:
            continue
        if time.time() - START > MAX_HOURS * 3600:
            sys.exit("Time limit reached: attach the output and run again")
        t0 = time.time()
        try:
            a, ic, ia = load(name)
            if name not in ions:              # isolated ions: only once per pair
                ions[name] = {"key": name, "E_ions": energy(a[ic], 1) + energy(a[ia], -1)}
                save(ions, "ions_sep60")
            axis = a[ia].get_center_of_mass() - a[ic].get_center_of_mass()
            d0 = np.linalg.norm(axis)
            a.positions[ia] += axis / d0 * s
            e = (energy(a, 0) - ions[name]["E_ions"]) * HA
        except Exception as err:
            print(f"{key}: FAILED ({str(err)[:150]})", flush=True)
            cupy.get_default_memory_pool().free_all_blocks()
            continue
        rows[key] = {"key": key, "name": name, "shift": s, "d_com": d0 + s, "wB97M-V": e,
                     "time_s": round(time.time() - t0)}
        save(rows, "dft_sep60")
        n = sum(k.rsplit("_", 1)[0] in NAMES for k in rows)
        print(f"GPU{PART} {key:20s} E_int = {e:7.1f}  ({time.time() - t0:.0f} s)  [{n}/{total}]", flush=True)
print(f"GPU{PART} FINISHED", flush=True)
