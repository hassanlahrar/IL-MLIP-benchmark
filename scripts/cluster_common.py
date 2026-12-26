"""Ion clusters: geometries and deformations shared by the DFT and the ML scripts."""
import json
import numpy as np
from ase import Atoms

SCALES = [1.0, 1.25, 1.5, 2.0, 3.0]        # all ions move apart together (rigid ions)
PULLS = [2.0, 4.0, 6.0, 10.0]              # one anion leaves the cluster (Angstrom)


def load(path="clusters.json"):
    out = {}
    for d in json.load(open(path)):
        a = Atoms(d["symbols"], positions=d["positions"])
        edge = np.cumsum([0] + d["sizes"])
        # n cations first, then n anions
        ions = [(np.arange(edge[i], edge[i + 1]), 1 if i < d["n"] else -1) for i in range(2 * d["n"])]
        out[d["key"]] = {"atoms": a, "ions": ions, "n": d["n"], "cation": d["cation"], "anion": d["anion"]}
    return out


def centers(a, ions):
    return np.array([a[i].get_center_of_mass() for i, _ in ions])


def expand(s, scale):
    a = s["atoms"].copy()
    c = centers(a, s["ions"])
    c0 = c.mean(0)
    for (i, _), ci in zip(s["ions"], c):
        a.positions[i] += (scale - 1) * (ci - c0)
    return a


def pull(s, dist):
    """Move the most exposed anion away from the rest of the cluster."""
    a = s["atoms"].copy()
    c = centers(a, s["ions"])
    an = [k for k, (_, q) in enumerate(s["ions"]) if q < 0]
    k = max(an, key=lambda j: np.linalg.norm(c[j] - c.mean(0)))
    rest = np.delete(c, k, axis=0).mean(0)
    u = (c[k] - rest) / np.linalg.norm(c[k] - rest)
    a.positions[s["ions"][k][0]] += dist * u
    return a


def geometries(s):
    """(label, kind, value, atoms)"""
    g = [(f"x{v:.2f}", "expand", v, expand(s, v)) for v in SCALES]
    if s["n"] > 1:
        g += [(f"p{v:.1f}", "pull", v, pull(s, v)) for v in PULLS]
    return g
