NOTE: The PEACE code has moved to https://github.com/flwalsh/lammps-peace.

# Unconstrained Monte Carlo

This repository contains the implementation of the Hamiltonian Monte Carlo method described in "Monte Carlo Simulations of Crystal Defects in Open Ensembles" (https://arxiv.org/abs/2506.12985v2) and "Finite-temperature grain boundary phases, transformations, and diagrams in alloys" (https://arxiv.org/abs/2609.34131).

The "MC" directory contains the actively developed version of unconstrained MC as a standalone "fix umc."  

Install by recursively copying MC/ into the src/ directory of a lammps release from https://github.com/lammps/lammps. The code was last tested with the 30Mar2026 release. 
```cp -r MC /path/to/lammps/src```

No special options are needed for compilation besides yes-MC or -DPKG_MC=yes for cmake.

Documentation is in progress in doc/src/fix_umc.rst. The original code from the paper is in the "paper" branch.

Two examples are provided in example/
