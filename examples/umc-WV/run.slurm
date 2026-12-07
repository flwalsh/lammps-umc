#!/bin/bash
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 100
#SBATCH --time 1:00:00
#SBATCH --account wcrack
#SBATCH --partition pdebug

LAMMPS="$HOME/build/lammps-30Mar2026/dane/lmp"

NPART=10
NPROC=10
# NB this run is a small example
# production runs used 112 ranks (1 node) per partition with an 18h walltime

srun -n ${SLURM_NTASKS} ${LAMMPS} -in gb.in \
  -partition ${NPART}x${NPROC} \
  -screen none -nonbuf
