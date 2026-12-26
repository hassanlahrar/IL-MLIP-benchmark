"""Build small ion clusters and write the Kaggle notebook.

In venv, from ~/IL_benchmark:  python make_clusters.py
Writes clusters.json (used by the ML models) and clusters_kaggle.ipynb (to import in Kaggle).

The ions keep their IL174 geometry (rigid). Only positions and orientations are optimized, with
Coulomb (Hartree-Fock Mulliken charges of the isolated ions) + UFF Lennard-Jones, so that none
of the tested potentials is favoured. Many random starts, lowest energy kept.
"""
import json
import time

import numpy as np
from pyscf import gto, scf
from scipy.optimize import approx_fprime, minimize
from scipy.spatial.transform import Rotation

from il174_common import load_il174

ANIONS = ["cl", "br", "dca", "bf4", "mes", "pf6"]         # [tos] and [NTf2] too large for the GPU
JOBS = [(c, a, n) for n in (1, 2) for c in ("c1mim", "c1mpyr") for a in ANIONS]
JOBS += [(c, a, 3) for c in ("c1mim", "c1mpyr") for a in ("cl", "br")]
JOBS += [(c, "cl", 4) for c in ("c1mim", "c1mpyr")]
STARTS = {1: 30, 2: 60, 3: 80, 4: 100}
UFF = {"H": (2.886, .044), "B": (4.083, .18), "C": (3.851, .105), "N": (3.66, .069), "O": (3.5, .06),
       "F": (3.364, .05), "P": (4.147, .305), "S": (4.035, .274), "Cl": (3.947, .227), "Br": (4.189, .251)}
RADIUS_SCALE = 0.90                                       # contacts close to those of IL174
KE = 1389.3546


def charges(ion, q):
    if len(ion) == 1:
        return np.array([float(q)])
    mol = gto.M(atom=list(zip(ion.get_chemical_symbols(), ion.positions)), basis="def2-svp",
                charge=q, verbose=0)
    mf = scf.RHF(mol).run()
    return np.array(mf.mulliken_pop(verbose=0)[1])


def build(cat, an, n, systems, cache):
    s = systems[f"{cat}-{an}-p1"]
    C, A = s["atoms"][s["idx_cat"]], s["atoms"][s["idx_an"]]
    ref = np.linalg.norm(C.positions[:, None] - A.positions[None], axis=-1).min()
    for m in (C, A):
        m.positions -= m.get_center_of_mass()
    if (cat, an) not in cache:
        cache[cat, an] = charges(C, 1), charges(A, -1)
    qc, qa = cache[cat, an]
    mol = [C] * n + [A] * n                               # n cations, then n anions
    X, size = [m.positions for m in mol], [len(m) for m in mol]
    q = np.concatenate([qc] * n + [qa] * n)
    el = sum([m.get_chemical_symbols() for m in mol], [])
    lab, off = np.repeat(range(2 * n), size), np.cumsum([0] + size)
    x = np.array([UFF[e][0] for e in el]) * RADIUS_SCALE
    d = np.array([UFF[e][1] for e in el]) * 4.184
    I, J = np.where(np.triu(lab[:, None] != lab[None], 1))
    xx, dd, qq = np.sqrt(x[I] * x[J]), np.sqrt(d[I] * d[J]), KE * q[I] * q[J]

    def place(v):
        v = v.reshape(2 * n, 6)
        return np.concatenate([Rotation.from_rotvec(v[k, 3:]).apply(X[k]) + v[k, :3] for k in range(2 * n)])

    def energy(v):
        P = place(v)
        D = P[I] - P[J]
        r = np.maximum(np.sqrt((D ** 2).sum(1)), 0.3)
        t = (xx / r) ** 6
        e = (qq / r + dd * (t * t - 2 * t)).sum()
        dr = -qq / r ** 2 + dd * (-12 * t * t + 12 * t) / r
        f = (dr / r)[:, None] * D
        F = np.zeros_like(P)
        np.add.at(F, I, f)
        np.add.at(F, J, -f)
        V, G = v.reshape(2 * n, 6), np.zeros((2 * n, 6))
        for k in range(2 * n):
            fk = F[off[k]:off[k + 1]]
            G[k, :3] = fk.sum(0)
            torque = np.cross(P[off[k]:off[k + 1]] - V[k, :3], fk).sum(0)
            w = V[k, 3:]
            th = np.linalg.norm(w) + 1e-12
            K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
            G[k, 3:] = (np.eye(3) + (1 - np.cos(th)) / th ** 2 * K + (th - np.sin(th)) / th ** 3 * K @ K).T @ torque
        return e, G.ravel()

    rng = np.random.default_rng(sum(map(ord, cat + an)) * 10 + n)
    best = None
    for i in range(STARTS[n]):
        rot = Rotation.random(2 * n, random_state=int(rng.integers(1e9))).as_rotvec()
        v = np.hstack([rng.normal(size=(2 * n, 3)) * 3.5 * n ** (1 / 3), rot]).ravel()
        r = minimize(energy, v, jac=True, method="L-BFGS-B", options={"maxiter": 800})
        if best is None or r.fun < best[0]:
            best = (r.fun, r.x)
    if n == 1:                                            # check of the analytical gradient
        w = best[1] + 0.05
        num = approx_fprime(w, lambda y: energy(y)[0], 1e-6)
        assert np.abs(num - energy(w)[1]).max() < 1e-2 * np.abs(num).max(), "wrong gradient"
    P = place(best[1])
    dist = np.linalg.norm(P[:, None] - P[None], axis=-1)
    dist[lab[:, None] == lab[None]] = 99
    P -= P.mean(0)
    return {"key": f"{cat}-{an}-n{n}", "cation": cat, "anion": an, "n": n, "sizes": size,
            "symbols": el, "positions": np.round(P, 5).tolist()}, best[0] / n, dist.min(), ref


def write_notebook(data):
    def cell(t):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": t.splitlines(True)}
    cells = [INSTALL, "%%writefile clusters.json\n" + json.dumps(data, separators=(",", ":")),
             "%%writefile cluster_common.py\n" + open("cluster_common.py").read(),
             "%%writefile dft_clusters.py\n" + open("dft_clusters.py").read(), LAUNCH]
    nb = {"cells": [cell(c) for c in cells], "nbformat": 4, "nbformat_minor": 4,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}}
    json.dump(nb, open("clusters_kaggle.ipynb", "w"), indent=1)


INSTALL = r'''# Settings on the right: Accelerator = GPU T4 x2, Internet = On
# Same installation as the notebook that worked: remove every CuPy, then install a single one
import os, importlib.util
W = "/kaggle/working"
!nvidia-smi -L
!pip install -q gpu4pyscf-cuda12x==1.9.4 ase 2>&1 | tail -1
P = os.path.dirname(importlib.util.find_spec("pyscf").submodule_search_locations[0])
!pip uninstall -y -q cupy cupy-cuda11x cupy-cuda12x cupy-cuda13x 2>&1 | tail -1
!rm -rf {P}/cupy {P}/cupyx {P}/cupy_backends
!pip install -q --no-cache-dir "cupy-cuda12x[ctk]==14.3.0" 2>&1 | tail -1
!pip list 2>/dev/null | grep -i -E "cupy|gpu4pyscf"
!python -c "import cupy as c, cupyx.cusolver; print('CuPy OK', c.linalg.eigh(c.eye(3))[0])"'''

LAUNCH = r'''import os, subprocess, sys, time
n = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU ")
print("GPUs:", n)
T0 = str(time.time())
def start(part, gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="2", T0=T0)
    return subprocess.Popen([sys.executable, "-W", "ignore", "dft_clusters.py", str(part)], env=env,
                            stdout=open(f"log{part}.txt", "a"), stderr=subprocess.STDOUT)
def show(seen):
    for p in (0, 1):
        if os.path.exists(f"log{p}.txt"):
            lines = open(f"log{p}.txt").read().splitlines()
            for l in lines[seen[p]:]:
                print(l, flush=True)
            seen[p] = len(lines)
seen = {0: 0, 1: 0}
for g in ([[(0, 0), (1, 1)]] if n >= 2 else [[(0, 0)], [(1, 0)]]):
    procs = [start(*x) for x in g]
    while any(p.poll() is None for p in procs):
        time.sleep(30)
        show(seen)
    show(seen)
!ls -la /kaggle/working'''


if __name__ == "__main__":
    systems, cache, out = {s["name"]: s for s in load_il174()}, {}, []
    for job in JOBS:
        t0 = time.time()
        d, e, contact, ref = build(*job, systems, cache)
        out.append(d)
        flag = "ok" if 1.8 < contact < 3.2 else "CHECK"
        print(f"{d['key']:14s} {len(d['symbols']):3d} atoms   E/n = {e:7.1f} kJ/mol   closest contact "
              f"{contact:.2f} A (IL174 pair {ref:.2f})   {flag}   {time.time() - t0:.0f} s", flush=True)
        json.dump(out, open("clusters.json", "w"))
    write_notebook(out)
    print("FINISHED -> clusters.json, clusters_kaggle.ipynb")
