"""Splits a cluster into its ion pairs of all types: cation-anion, cation-cation, anion-anion."""
import numpy as np

from cluster_common import expand, load

FACTORS = [1.0, 1.5, 2.0, 3.0]


def dimers(s, factor):
    """For each couple of ions: i, j, type, total charge, atoms, closest contact."""
    at, ions, out = expand(s, factor), s["ions"], []
    for a in range(len(ions)):
        for b in range(a + 1, len(ions)):
            (ia, qa), (ib, qb) = ions[a], ions[b]
            d = np.linalg.norm(at.positions[ia][:, None] - at.positions[ib][None], axis=-1).min()
            kind = "CA" if qa * qb < 0 else ("CC" if qa > 0 else "AA")
            out.append((a, b, kind, qa + qb, at[np.concatenate([ia, ib])], d))
    return out


def single_ions(s):
    """The cation and the anion (rigid: identical in all clusters of the same combination)."""
    i, j = s["ions"][0][0], s["ions"][s["n"]][0]
    return s["atoms"][i], s["atoms"][j]
