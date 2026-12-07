#!/bin/bash
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 112
#SBATCH --time 1:00:00
#SBATCH --account wcrack
#SBATCH --partition pdebug

LAMMPS="$HOME/build/lammps-30Mar2026/dane/lmp"

NPART=4
NPROC=28

srun -n ${SLURM_NTASKS} ${LAMMPS} -in gb.in \
  -partition ${NPART}x${NPROC} \
  -screen none -nonbuf
