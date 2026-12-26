"""IL174 helpers: load geometries + CCSD(T)/CBS correlation energies, split ion pairs.

Atom order is NOT consistent in the IL174 files (anion first for some pairs),
so cation and anion are separated by bond connectivity.
"""
import glob
import os

import numpy as np
from ase.io import read
from ase.neighborlist import natural_cutoffs, NeighborList
from scipy.sparse.csgraph import connected_components

GEOM_DIR = os.path.expanduser("~/IL_benchmark/data/group-wiki/Databases/IL174/geometries")
CORR_CSV = os.path.expanduser("~/IL_benchmark/data/IL174_corr_ccsdt_cbs.csv")

ANION_FORMULA = {"bf4": "BF4", "br": "Br", "cl": "Cl", "dca": "C2N3",
                 "mes": "CH3O3S", "ntf2": "C2F6NO4S2", "pf6": "F6P", "tos": "C7H7O3S"}


def split_ions(atoms, anion_key):
    """Return (cation_indices, anion_indices) using covalent connectivity."""
    nl = NeighborList(natural_cutoffs(atoms), self_interaction=False, bothways=True)
    nl.update(atoms)
    n, labels = connected_components(nl.get_connectivity_matrix(sparse=True))
    target = ANION_FORMULA[anion_key]
    anion = None
    for lab in range(n):
        idx = np.where(labels == lab)[0]
        if atoms[idx].get_chemical_formula() == target:
            anion = idx
            break
    if anion is None:
        raise ValueError(f"anion {target} not found ({n} fragments)")
    cation = np.setdiff1d(np.arange(len(atoms)), anion)
    return cation, anion


def load_il174():
    """List of dicts: name, cation, anion, atoms, idx_cat, idx_an, E_corr (kJ/mol or None)."""
    corr = {}
    if os.path.exists(CORR_CSV):
        for line in open(CORR_CSV):
            k, v = line.strip().split(",")
            corr[k] = float(v)
    systems = []
    for f in sorted(glob.glob(os.path.join(GEOM_DIR, "*.xyz"))):
        name = os.path.basename(f)[:-4]
        cat, an, _ = name.split("-")
        atoms = read(f, format="xyz")
        ic, ia = split_ions(atoms, an)
        systems.append({"name": name, "cation": cat, "anion": an, "atoms": atoms,
                        "idx_cat": ic, "idx_an": ia, "E_corr": corr.get(name)})
    return systems
