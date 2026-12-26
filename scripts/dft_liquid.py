import glob, os, shutil, sys, time
import cupy
import numpy as np, pandas as pd
from pyscf import gto
from gpu4pyscf import dft
from cluster_common import load

PART, W = int(sys.argv[1]), "/kaggle/working"
HA, BOHR = 2625.499639, 0.529177210903
MAX_HOURS, START = 10.8, float(os.environ["T0"])
OUT = f"{W}/dft_liquid_part{PART}.csv"
CLAIM = f"{W}/claims"            # one empty file per group taken by a GPU
os.makedirs(CLAIM, exist_ok=True)
C = load(f"{W}/liquid_clusters.json")

if not os.path.exists(OUT):      # results of an earlier session added as input
    old = glob.glob(f"/kaggle/input/**/dft_liquid_part{PART}.csv", recursive=True)
    if old:
        shutil.copy(old[0], OUT)


def run(atoms, charge, grad=False):
    """wB97M-V/def2-TZVPD, same settings as before (hartree, hartree/bohr)."""
    mol = gto.M(atom=list(zip(atoms.get_chemical_symbols(), atoms.positions.tolist())),
                unit="Angstrom", basis="def2-tzvpd", charge=charge, spin=0, verbose=0)
    mf = dft.RKS(mol, xc="wb97m-v").density_fit()
    mf.nlc, mf.grids.level, mf.nlcgrids.level, mf.conv_tol = "vv10", 3, 1, 1e-9
    e, g = float(mf.kernel()), None
    if not mf.converged:
        raise RuntimeError("SCF not converged")
    if grad:
        g = mf.nuc_grad_method().kernel()
        g = np.asarray(g.get() if hasattr(g, "get") else g)
    del mf
    cupy.get_default_memory_pool().free_all_blocks()
    cupy.get_default_pinned_memory_pool().free_all_blocks()
    return e, g


def finished():
    """Groups with a result, on either GPU, in this session or an earlier one."""
    out = set()
    for f in glob.glob(f"{W}/dft_liquid_part*.csv") + glob.glob("/kaggle/input/**/dft_liquid_part*.csv", recursive=True):
        try:
            out |= set(pd.read_csv(f).key)
        except Exception:
            pass
    return out


def take(key):
    """True for the first process that asks for this group (also false after a restart)."""
    try:
        os.close(os.open(f"{CLAIM}/{key}", os.O_CREAT | os.O_EXCL))
        return True
    except FileExistsError:
        return False


def compute(key):
    s, t = C[key], time.time()
    try:
        nao = gto.M(atom=list(zip(s["atoms"].get_chemical_symbols(), s["atoms"].positions.tolist())),
                    basis="def2-tzvpd", verbose=0).nao
        e, g = run(s["atoms"], 0, grad=True)
        e -= sum(run(s["atoms"][i], q)[0] for i, q in s["ions"])
    except Exception as err:
        print(f"GPU{PART} {key}: FAILED ({str(err)[:120]})", flush=True)
        cupy.get_default_memory_pool().free_all_blocks()
        return False
    r = {"key": key, "liquid": key.split("-n")[0], "n": s["n"], "wB97M-V": e * HA, "nao": nao,
         "fit": True, "time_s": round(time.time() - t)}
    for k, (i, _) in enumerate(s["ions"]):          # net force on each ion, kJ/mol/Angstrom
        r.update({f"F{k}{x}": v for x, v in zip("xyz", -g[i].sum(0) * HA / BOHR)})
    rows.append(r)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"GPU{PART} {key:18s} E_int = {e * HA:8.1f}   {nao} functions   ({r['time_s']} s)", flush=True)
    return True


def late():
    if time.time() - START > MAX_HOURS * 3600:
        print(f"GPU{PART} time limit reached", flush=True)
        return True
    return False


rows = pd.read_csv(OUT).to_dict("records") if os.path.exists(OUT) else []
num = lambda k: int(k[-2:])
big = lambda k: k.startswith("c3mpyr") and C[k]["n"] == 2
first = sorted((k for k in C if C[k]["n"] < 3 and not big(k)), key=lambda k: (num(k), C[k]["n"], k))
last = sorted((k for k in C if big(k)), key=num)
done = finished()
print(f"GPU{PART}: step 1, {len(first)} groups for the two GPUs, {sum(k in done for k in first)} already done", flush=True)
for key in first:                # step 1: each GPU takes the next free group
    if late():
        break
    if key not in done and take(key):
        compute(key)
if PART == 0:                    # step 2: large groups, alone on the machine (memory)
    n = 0
    while not os.path.exists(f"{W}/free1") and n < 300:
        if n % 60 == 0:
            print("GPU0 waits for the end of GPU1", flush=True)
        n += 1
        time.sleep(10)
    print(f"GPU0: step 2, {len(last)} groups of 2 pairs of c3mpyr-dca", flush=True)
    for key in last:
        done = finished()
        lost = [k for k in last if os.path.exists(f"{CLAIM}/{k}") and k not in done]
        if len(lost) >= 2:       # does not fit on this GPU: do not spend more hours on it
            print("Step 2 stopped after two failures", flush=True)
            break
        if late():
            break
        if key not in done and take(key):
            compute(key)
else:
    open(f"{W}/free1", "w").write("ok")
print(f"GPU{PART} FINISHED", flush=True)
