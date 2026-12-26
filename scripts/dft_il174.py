import glob, os, sys, time
import cupy
import numpy as np, pandas as pd
from ase.io import read, write
from ase.neighborlist import natural_cutoffs, NeighborList
from scipy.sparse.csgraph import connected_components
from pyscf import gto
from gpu4pyscf import dft

W = "/kaggle/working"
HA = 2625.499639
BASIS = "def2-tzvpd"
MAX_HOURS = 10.5                    # stop cleanly before the 12 h session limit
START = time.time()
ANION = {"bf4": "BF4", "br": "Br", "cl": "Cl", "dca": "C2N3", "mes": "CH3O3S",
         "ntf2": "C2F6NO4S2", "pf6": "F6P", "tos": "C7H7O3S"}
N_CAT = {"BMIm": 25, "BMPyr": 30}   # Tartu files: cation atoms come first
CURVES = ["BMImCl", "BMImBF4", "BMImPF6", "BMImTFSI", "BMPyrTFSI"]
SHIFTS = [-0.3, 0.0, 0.3, 0.6, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0]   # Angstrom


def free_gpu():
    for i in range(cupy.cuda.runtime.getDeviceCount()):
        with cupy.cuda.Device(i):
            cupy.get_default_memory_pool().free_all_blocks()


def energy(atoms, charge, idx_an=None):
    """wB97M-V energy (Ha), same settings as run_dft.py. Optional Mulliken anion charge."""
    mol = gto.M(atom=list(zip(atoms.get_chemical_symbols(), atoms.positions.tolist())),
                unit="Angstrom", basis=BASIS, charge=charge, spin=0, verbose=0)
    mf = dft.RKS(mol, xc="wb97m-v").density_fit()
    mf.nlc = "vv10"
    mf.grids.level = 3
    mf.nlcgrids.level = 1
    mf.conv_tol = 1e-9
    e = float(mf.kernel())
    if not mf.converged:
        raise RuntimeError("SCF not converged")
    q = float("nan")
    if idx_an is not None:
        dm = cupy.asnumpy(mf.make_rdm1())
        pop = np.einsum("ij,ji->i", dm, mol.intor("int1e_ovlp"))
        sl = mol.aoslice_by_atom()
        q = float(sum(mol.atom_charge(int(i)) - pop[sl[i, 2]:sl[i, 3]].sum() for i in idx_an))
    del mf
    free_gpu()
    return e, q


def split_il174(a, key):
    nl = NeighborList(natural_cutoffs(a), self_interaction=False, bothways=True)
    nl.update(a)
    n, lab = connected_components(nl.get_connectivity_matrix(sparse=True))
    for k in range(n):
        idx = np.where(lab == k)[0]
        if a[idx].get_chemical_formula() == ANION[key]:
            return np.setdiff1d(np.arange(len(a)), idx), idx
    raise ValueError("anion not found")


def load_previous(fname):
    """Resume from this session, or from an earlier run attached as notebook input."""
    files = glob.glob(f"/kaggle/input/**/{fname}", recursive=True) + glob.glob(f"{W}/{fname}")
    rows = {}
    for f in files:
        for r in pd.read_csv(f).to_dict("records"):
            rows[r["key"]] = r
    return rows


def save(rows, fname):
    pd.DataFrame(list(rows.values())).to_csv(f"{W}/{fname}", index=False)


def out_of_time():
    return time.time() - START > MAX_HOURS * 3600


def check():
    a = read(f"{W}/SCAN/xyz/BMImCl.xyz")
    e = (energy(a, 0)[0] - energy(a[:25], 1)[0] - energy(a[25:], -1)[0]) * HA
    print(f"CHECK BMImCl = {e:.1f}   (PC: -405.6)", flush=True)
    if abs(e + 405.6) > 0.5:
        sys.exit("Different from the PC value: stop")


def dissociation():
    fname = "dft_dissociation.csv"
    rows = load_previous(fname)
    os.makedirs(f"{W}/dissociation_xyz", exist_ok=True)
    for name in CURVES:
        a = read(f"{W}/SCAN/xyz/{name}.xyz")
        n = N_CAT["BMPyr" if name.startswith("BMPyr") else "BMIm"]
        ia = np.arange(n, len(a))
        axis = a[n:].get_center_of_mass() - a[:n].get_center_of_mass()
        d0 = np.linalg.norm(axis)
        frag = None
        for s in SHIFTS:
            key = f"{name}_{s:+.1f}"
            b = a.copy()
            b.positions[n:] += axis / d0 * s          # rigid shift of the anion
            write(f"{W}/dissociation_xyz/{key}.xyz", b)
            if key in rows:
                continue
            if out_of_time():
                print("Time limit reached"); return
            t0 = time.time()
            try:
                if frag is None:
                    frag = energy(a[:n], 1)[0] + energy(a[n:], -1)[0]
                e, q = energy(b, 0, ia)
            except Exception as err:
                print(f"{key}: FAILED ({str(err)[:150]})", flush=True)
                free_gpu(); continue
            rows[key] = {"key": key, "name": name, "shift": s, "d_com": d0 + s,
                         "wB97M-V": (e - frag) * HA, "q_anion": q}
            save(rows, fname)
            print(f"{key:18s} d = {d0 + s:5.2f} A  E_int = {(e - frag) * HA:8.1f}  "
                  f"q(anion) = {q:5.2f}  ({time.time() - t0:.0f} s)", flush=True)


def il174():
    fname = "dft_il174.csv"
    rows = load_previous(fname)
    geo = f"{W}/group-wiki/Databases/IL174/geometries"
    names = [os.path.basename(f)[:-4] for f in glob.glob(geo + "/*.xyz")]
    names.sort(key=lambda x: (not x.endswith("-p1"), x))     # one conformer per IL first
    for name in names:
        if name in rows:
            continue
        if out_of_time():
            print("Time limit reached"); return
        t0 = time.time()
        try:
            a = read(f"{geo}/{name}.xyz", format="xyz")
            ic, ia = split_il174(a, name.split("-")[1])
            e = (energy(a, 0)[0] - energy(a[ic], 1)[0] - energy(a[ia], -1)[0]) * HA
        except Exception as err:
            print(f"{name}: FAILED ({str(err)[:150]})", flush=True)
            free_gpu(); continue
        rows[name] = {"key": name, "wB97M-V": e, "time_s": round(time.time() - t0)}
        save(rows, fname)
        print(f"{name:16s} E_int = {e:8.1f}  ({time.time() - t0:.0f} s)  "
              f"[{len(rows)}/{len(names)}]", flush=True)


check()
dissociation()
il174()
