"""Classical MD of one ionic liquid (80 ion pairs, CL&P force field written by fftool) on GPU.
python md_openmm.py c2mim-bf4        500 K, cooling to 350 K, 1 ns equilibration, 4 ns production."""
import os, subprocess, sys, time

import numpy as np
import openmm as mm
from openmm import app, unit as u

LIQ = {"c2mim-bf4": ("c2c1im", "BF4", 10.0), "c2mim-dca": ("c2c1im", "dca", 9.5),
       "c3mpyr-dca": ("c3c1pyrr", "dca", 7.5)}
name = sys.argv[1]
cat, an, rho = LIQ[name]
F = float(os.environ.get("MD_SCALE", 1))                 # < 1 only for a quick test
os.makedirs(name, exist_ok=True)
for f in ("fftool", "il.ff", cat + ".zmat", an + ".zmat"):
    open(f"{name}/{f}", "w").write(open(f).read())
os.chdir(name)
ff = [sys.executable, "fftool", "80", cat + ".zmat", "80", an + ".zmat", "--rho", str(rho)]
subprocess.run(ff, check=True, stdout=subprocess.DEVNULL)
r = subprocess.run(["packmol"], stdin=open("pack.inp"), capture_output=True, text=True)
if "Success" not in r.stdout:
    sys.exit(f"{name}: packmol failed")
subprocess.run(ff + ["--xml"], check=True, stdout=subprocess.DEVNULL)

pdb = app.PDBFile("config.pdb")
system = app.ForceField("field.xml").createSystem(
    pdb.topology, nonbondedMethod=app.PME, nonbondedCutoff=1.0 * u.nanometer, constraints=app.HBonds)
baro = mm.MonteCarloBarostat(100 * u.bar, 500 * u.kelvin, 25)
system.addForce(baro)
integ = mm.LangevinMiddleIntegrator(500 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
integ.setRandomNumberSeed(2026)
names = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
plat = next(p for p in ("CUDA", "OpenCL", "CPU") if p in names)
sim = app.Simulation(pdb.topology, system, integ, mm.Platform.getPlatformByName(plat))
print(f"{name}: platform {plat}", flush=True)
if plat == "CPU" and F == 1:
    sys.exit(f"{name}: no GPU found by OpenMM, stop (platforms: {names})")
sim.context.setPositions(pdb.positions)
sim.minimizeEnergy(maxIterations=max(50, int(2000 * min(F, 1))))
sim.context.setVelocitiesToTemperature(500 * u.kelvin, 1)


def setT(T, p):
    integ.setTemperature(T * u.kelvin)
    sim.context.setParameter(mm.MonteCarloBarostat.Temperature(), T * u.kelvin)
    sim.context.setParameter(mm.MonteCarloBarostat.Pressure(), p * u.bar)


mass = sum(system.getParticleMass(i).value_in_unit(u.dalton) for i in range(system.getNumParticles()))


def density():
    L = sim.context.getState().getPeriodicBoxVectors()[0][0].value_in_unit(u.nanometer)
    return mass * 1.66053907e-3 / L ** 3, L * 10


def ns(x):
    return max(1, int(x * F * 500000))


t = time.time()
sim.step(ns(0.2))
setT(500, 1)
sim.step(ns(0.3))
print(f"{name}: 500 K, density {density()[0]:.3f} g/cm3, "
      f"{0.5 * F / (time.time() - t) * 86400:.0f} ns/day", flush=True)
for T in range(490, 349, -10):
    setT(T, 1)
    sim.step(ns(0.5 / 15))
sim.step(ns(1.0))

atoms = list(pdb.topology.atoms())
el = [a.element.symbol for a in atoms]
mol = [a.residue.index + 1 for a in atoms]
rho = []
with open("dump.lammpstrj", "w") as f:                   # same format as LAMMPS, whole molecules
    for k in range(40):
        for _ in range(5):
            sim.step(ns(0.02))
            rho.append(density()[0])
        x = sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.angstrom)
        L = density()[1]
        f.write(f"ITEM: TIMESTEP\n{k}\nITEM: NUMBER OF ATOMS\n{len(el)}\nITEM: BOX BOUNDS pp pp pp\n")
        f.write(f"0 {L}\n" * 3 + "ITEM: ATOMS id mol type element q xu yu zu\n")
        for i in range(len(el)):
            f.write(f"{i + 1} {mol[i]} 1 {el[i]} 0 {x[i, 0]:.4f} {x[i, 1]:.4f} {x[i, 2]:.4f}\n")
print(f"{name}: MD FINISHED, density {np.mean(rho):.3f} g/cm3 at 350 K "
      f"(first half {np.mean(rho[:100]):.3f}, second half {np.mean(rho[100:]):.3f}), "
      f"{(time.time() - t) / 60:.0f} min", flush=True)
open("density.txt", "w").write(f"{np.mean(rho):.4f}\n")
