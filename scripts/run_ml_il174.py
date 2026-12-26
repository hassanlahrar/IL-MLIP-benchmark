"""ML interaction energies (and ion-pair energies) for IL174.

  venv      :  python run_ml_il174.py mace     -> results/il174_mace_orb.csv
  venv_uma  :  python run_ml_il174.py uma      -> results/il174_uma.csv

For each model two columns are written:
  <model>          E_int = E(pair) - E(cation) - E(anion), frozen fragments (kJ/mol)
  <model>|E_pair   total energy of the ion pair (kJ/mol), for the conformer-ranking test
Results are saved after each model; finished models are skipped on restart.
"""
import os
os.environ["TORCHDYNAMO_DISABLE"] = "1"      # Orb: avoid torch.compile (no Python.h)

import sys
import time
import warnings

import pandas as pd

from il174_common import load_il174

warnings.filterwarnings("ignore")
EV_TO_KJMOL = 96.48533212
DEVICE = "cpu"


def models_mace():
    def mace_off23():
        from mace.calculators import mace_off
        return mace_off(model="medium", device=DEVICE, default_dtype="float64")

    def mace_mp():
        from mace.calculators import mace_mp
        return mace_mp(model="medium", device=DEVICE, default_dtype="float64")

    def mace_omol():
        from mace.calculators import mace_omol
        return mace_omol(device=DEVICE, default_dtype="float64")

    def orb_omat():
        from orb_models.forcefield import pretrained
        from orb_models.forcefield.calculator import ORBCalculator
        return ORBCalculator(pretrained.orb_v3_conservative_inf_omat(device=DEVICE), device=DEVICE)

    return {"MACE-OFF23-M": (mace_off23, False), "MACE-MP-0-M": (mace_mp, False),
            "MACE-OMol-0": (mace_omol, True), "Orb-v3-OMat": (orb_omat, False)}


def models_uma():
    def uma_s():
        from fairchem.core import FAIRChemCalculator, pretrained_mlip
        pu = pretrained_mlip.get_predict_unit("uma-s-1p1", device=DEVICE,
                                              inference_settings="single_point_fp64")
        return FAIRChemCalculator(pu, task_name="omol")

    return {"UMA-OMol (uma-s-1p1)": (uma_s, True)}


def energies(calc, s, charges):
    """Return (E_int, E_pair) in kJ/mol."""
    pair = s["atoms"].copy()
    cat = s["atoms"][s["idx_cat"]].copy()
    an = s["atoms"][s["idx_an"]].copy()
    e = []
    for atoms, q in ((pair, 0), (cat, 1), (an, -1)):
        if charges:
            atoms.info.update({"charge": q, "spin": 1})
        atoms.calc = calc
        e.append(atoms.get_potential_energy() * EV_TO_KJMOL)
    return e[0] - e[1] - e[2], e[0]


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "mace"
    models = models_mace() if which == "mace" else models_uma()
    out = f"results/il174_{'mace_orb' if which == 'mace' else 'uma'}.csv"
    os.makedirs("results", exist_ok=True)

    systems = load_il174()
    if os.path.exists(out):
        df = pd.read_csv(out)
    else:
        df = pd.DataFrame([{"name": s["name"], "cation": s["cation"], "anion": s["anion"],
                            "E_corr": s["E_corr"]} for s in systems])

    for name, (builder, charges) in models.items():
        if name in df.columns and df[name].notna().any():
            print(f"[already done] {name}")
            continue
        try:
            calc = builder()
        except Exception as err:
            print(f"[skip] {name}: could not load ({err})")
            continue
        t0 = time.time()
        eint, epair = [], []
        for s in systems:
            try:
                a, b = energies(calc, s, charges)
            except Exception as err:          # e.g. element not covered by the model
                print(f"  {name} failed on {s['name']}: {str(err).splitlines()[0][:80]}")
                a = b = float("nan")
            eint.append(a)
            epair.append(b)
        df[name] = eint
        df[name + "|E_pair"] = epair
        df.to_csv(out, index=False)
        print(f"[done] {name} in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
