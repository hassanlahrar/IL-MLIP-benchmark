"""Cuts groups of 1, 2 and 3 neighbouring ion pairs out of the simulated liquids, at random.
Random frame and random cation; the closest anion is added, then the closest cation, and so on,
until the group has n pairs. Nothing is optimized or selected. Writes liquid_clusters.json."""
import json

import numpy as np

LIQUIDS = {"c2mim-bf4": {1: 10, 2: 25, 3: 6}, "c2mim-dca": {1: 10, 2: 25, 3: 6},
           "c3mpyr-dca": {1: 10, 2: 25}}
NPAIR = 80


def frames(path):
    """Yields (step, box length, {molecule: (elements, positions)})."""
    with open(path) as f:
        while f.readline():
            step = int(f.readline())
            f.readline()
            n = int(f.readline())
            f.readline()
            box = [[float(x) for x in f.readline().split()[:2]] for _ in range(3)]
            col = f.readline().split()[2:]
            c = [col.index(k) for k in ("mol", "element", "xu", "yu", "zu")]
            mol = {}
            for _ in range(n):
                t = f.readline().split()
                mol.setdefault(int(t[c[0]]), []).append((t[c[1]], [float(t[k]) for k in c[2:]]))
            yield step, box[0][1] - box[0][0], {
                k: ([a for a, _ in v], np.array([p for _, p in v])) for k, v in mol.items()}


def nearest(group, mols, ids, L):
    """Closest ion (image included) to the ions already in the group, atom-atom distance."""
    best = None
    for m in ids:
        x = mols[m][1]
        for g in group:
            y = x - L * np.round((x.mean(0) - g.mean(0)) / L)
            d = np.linalg.norm(y[:, None] - g[None], axis=-1).min()
            if best is None or d < best[0]:
                best = (d, m, y)
    return best


def cut(mols, seed, n, L):
    cat, an = [seed], []
    group = [mols[seed][1]]
    pos = {seed: mols[seed][1]}
    contact = []
    while len(an) < n:
        for lst, lo in ((an, NPAIR + 1), (cat, 1)):
            if len(lst) == n:
                continue
            d, m, y = nearest(group, mols, [k for k in range(lo, lo + NPAIR) if k not in pos], L)
            lst.append(m)
            group.append(y)
            pos[m] = y
            contact.append(d)
    order = cat + an                                   # cations first, then anions
    sym = sum([mols[m][0] for m in order], [])
    p = np.concatenate([pos[m] for m in order])
    return sym, p - p.mean(0), [len(pos[m]) for m in order], contact


def main():
    rng, out = np.random.default_rng(2026), []
    for liq, number in LIQUIDS.items():
        fr = list(frames(f"{liq}/dump.lammpstrj"))
        if len(fr) > 1:
            fr = fr[1:]                                # first frame = end of the equilibration
        used = set()
        for n, count in number.items():
            for k in range(count):
                while True:
                    f, seed = int(rng.integers(len(fr))), int(rng.integers(1, NPAIR + 1))
                    if (f, seed) not in used:
                        break
                used.add((f, seed))
                step, L, mols = fr[f]
                sym, p, sizes, contact = cut(mols, seed, n, L)
                assert len({len(mols[m][0]) for m in range(1, NPAIR + 1)}) == 1
                c, a = liq.split("-")
                out.append({"key": f"{liq}-n{n}-{k:02d}", "cation": c, "anion": a, "n": n, "sizes": sizes,
                            "symbols": sym, "positions": np.round(p, 5).tolist(), "step": step,
                            "contacts": np.round(contact, 2).tolist()})
        d = [o for o in out if o["key"].startswith(liq)]
        cc = np.concatenate([o["contacts"] for o in d])
        print(f"{liq}: {len(fr)} frames, {len(d)} groups, contacts {cc.min():.2f}-{cc.max():.2f} A, "
              f"mean {cc.mean():.2f}, up to {max(len(o['symbols']) for o in d)} atoms", flush=True)
    json.dump(out, open("liquid_clusters.json", "w"))
    ok = True
    for liq, (lo, hi) in {"c2mim-bf4": (1.10, 1.35), "c2mim-dca": (0.95, 1.18), "c3mpyr-dca": (0.88, 1.10)}.items():
        rho = float(open(f"{liq}/density.txt").read())
        good = lo < rho < hi
        ok &= good
        print(f"{liq}: density {rho:.3f} g/cm3 {'ok' if good else 'NOT EXPECTED'}")
    cmin = min(min(o["contacts"]) for o in out)
    ok &= 1.4 < cmin
    print(f"closest contact {cmin:.2f} A {'ok' if cmin > 1.4 else 'TOO SHORT'}")
    if ok:
        open("GEOMETRIES_OK", "w").write("ok")
        print(f"GEOMETRIES OK: {len(out)} groups")
    else:
        print("GEOMETRIES REFUSED: the DFT will not start")


if __name__ == "__main__":
    main()
