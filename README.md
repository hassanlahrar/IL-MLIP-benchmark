# Machine-learned interatomic potentials for ionic liquids: from ion pairs to clusters

Data and scripts of the article

> E. H. Lahrar, *From Ion Pairs to Clusters: What Does a Machine-Learned Interatomic Potential Need to Describe Ionic Liquids?* (submitted)

Five potentials (UMA, MACE-OMol, MACE-POLAR-1, AIMNet2, AIMNet2-2025) are compared with CCSD(T)/CBS and
ωB97M-V/def2-TZVPD for imidazolium and pyrrolidinium ionic liquids: ion pairs at contact, separated ions,
clusters of two and three ion pairs, and groups of ions taken from simulations of three liquids.

## Data (`data/`)

Energies in kJ/mol, distances in Å, charges in e, forces in kJ/mol/Å. Interaction energies are relative to the
isolated ions in the same geometry. Empty cells: not calculated.

| File | Content |
|---|---|
| `il174_contact.csv` | 174 ion pairs of IL174: Hartree-Fock (`E_HF_CP`), correlation (`E_corr_CCSDT_CBS`) and total benchmark energy (`E_int_CCSDT_CBS`), ωB97M-V, and all potentials |
| `separation_60.csv` | Rigid separation of the ions for the 60 cation-anion combinations: energies, and charge of the anion (`*_q_anion`) |
| `long_range_parameters.csv` | Fit E = E_inf + k E(ωB97M-V) at 6, 8 and 10 Å, and missing charge 1 - abs(q) of the anion |
| `b97-3c_separated_ions.csv` | Charge of the anion and interaction energy of the separated ions with B97-3c |
| `clusters.json` | Geometries of the clusters (cations first, then anions; `sizes` gives the number of atoms of each ion) |
| `clusters_energies.csv` | Total interaction energies of the clusters. `expand`: all ions moved apart by a factor; `pull`: one anion displaced |
| `clusters_ion_forces_charges.csv` | Net force (`F0x`...) and charge (`q0`...) of each ion, in the order of `clusters.json` |
| `ion_pairs_in_clusters.csv` | Interaction energies of the pairs of ions (`i`, `j`) of the clusters: cation-anion (CA), cation-cation (CC), anion-anion (AA) |
| `zero_charge_test.csv` | Total energies of the separated ion pairs and of the ions with their real charge and with zero charge (UMA, MACE-OMol) |
| `b97-3c_contact.csv` | B97-3c interaction energies of IL174 and of the clusters, and their GGA, D3, and SRB parts |
| `liquid_groups.json` | Geometries of the groups cut out of the liquids, same format as `clusters.json` |
| `liquid_energies.csv` | Total interaction energies of the groups. The potentials were applied to 117 groups, 104 of which were calculated with DFT |
| `liquid_ion_forces_charges.csv` | Net force and charge of each ion of the groups |

Names such as `c4mim-bf4-p1` give the cation, the anion, and the conformation of IL174.

## Scripts (`scripts/`)

| Script | Use |
|---|---|
| `run_hf_il174.py` | Counterpoise-corrected Hartree-Fock energies (PySCF) |
| `run_ml_il174.py`, `run_polar.py`, `run_aimnet.py` | Potentials for IL174 |
| `dft_il174.py` | ωB97M-V energies of the ion pairs at contact (GPU4PySCF) |
| `dft_sep60.py`, `run_sep60_ml.py`, `run_b973c_60.py` | Separation of the ions: DFT (GPU4PySCF), potentials, B97-3c |
| `make_clusters.py`, `dft_clusters.py`, `run_clusters_ml.py` | Construction of the clusters, DFT, potentials |
| `dft_manybody.py`, `run_two_dimers.py`, `run_manybody_ml.py` | Pairs of ions of the clusters: DFT, potentials |
| `run_b973c_contact.py` | B97-3c energies at contact |
| `md_openmm.py`, `make_liquid_clusters.py` | Classical simulations of the liquids, selection of the groups |
| `dft_liquid.py`, `run_liquid_ml.py` | Groups of the liquids: DFT, potentials |
| `il174_common.py`, `sep60_names.py`, `cluster_common.py`, `manybody_common.py` | Shared functions |

The scripts expect the working
directory `~/IL_benchmark`, and `clusters.json` next to the cluster scripts; the DFT scripts were written for Kaggle
notebooks with two GPUs.

The simulations require fftool and the CL&P force field (`il.ff`, `.zmat` files), available at
https://github.com/paduagroup, as well as OpenMM and Packmol.

## Sources to cite

The IL174 geometries and correlation energies are not original to this work:

- J. Rigby, E. I. Izgorodina, *J. Chem. Theory Comput.* **2014**, 10, 3111-3122 (geometries, correlation energies)
- Z. L. Seeger, E. I. Izgorodina, *J. Comput. Chem.* **2022**, 43, 106-120 (correlation energies of three ion pairs)

The geometries are available at https://github.com/mccg-pas/group-wiki (`Databases/IL174`). The ions in
`clusters.json` have the IL174 geometries.

## Use of AI

The scripts were written with the assistance of Claude (Anthropic). The calculations were run by the author.

## License

Data produced in this work: CC BY 4.0. Scripts: MIT (see `LICENSE`).

Contact: El Hassane Lahrar, lahrar.el@gmail.com
