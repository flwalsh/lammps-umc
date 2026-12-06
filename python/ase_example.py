#!/usr/bin/env python
"""ase_example.py CHECKPOINT -- evaluate three Au-Co-Rh structures with the ASE calculator"""
import sys

import numpy as np
from ase import Atoms

from peacemaker import PeaceCalculator

structures = [
    (Atoms(["Rh", "Rh", "Rh", "Rh", "Rh"],
           positions=[[-0.00124, -0.0006, 0.0009], [-1.21105, -1.7572, -1.72498], [-0.1702, 0.32365, -2.93803],
                      [-2.97224, -0.10375, -2.96754], [-1.9318, 1.97652, -4.18047]],
           cell=[[1.64264101, -1.45756713, -1.45700433], [-3.2525963, -3.04660131, 0.16435507],
                 [-1.53331108, 4.72348128, -4.61241178]],
           pbc=True), -28.27808966),
    (Atoms(["Au", "Au", "Co", "Co"],
           positions=[[1.30239, -5.65428, -4.89909], [0.64031, -2.02259, -1.5693], [-1.49172, -3.2579, -2.37877],
                      [1.07324, -3.79044, -3.3574]],
           cell=[[-0.89403711, -3.30738223, 0.28342565], [-0.86088989, 0.11445165, -2.65939284],
                 [3.12731473, -4.30920717, -3.91922038]],
           pbc=True), -13.85653217),
    (Atoms(["Au", "Rh", "Rh", "Rh", "Rh"],
           positions=[[3.59685, 3.60048, -1.45866], [1.40274, 1.30932, -1.18765], [2.61553, 2.85977, -2.66927],
                      [0.13079, 2.50019, -2.27971], [1.19655, 3.77936, -3.61652]],
           cell=[[0.00292269, 2.57544674, 0.02853226], [3.7698416, 1.27803964, -1.29343698],
                 [-1.18791714, 1.24433081, -3.7085481]],
           pbc=True), 27.5667828),
]

calc = PeaceCalculator(sys.argv[1])
print(f"{'formula':>10} {'E (eV)':>12} {'E_DFT (eV)':>12} {'dE/atom':>10} {'max |F| (eV/A)':>15}")
for atoms, e_dft in structures:
    atoms.calc = calc
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    print(f"{atoms.get_chemical_formula():>10} {energy:12.5f} {e_dft:12.5f} "
          f"{(energy - e_dft) / len(atoms):10.5f} {np.linalg.norm(forces, axis=1).max():15.5f}")
