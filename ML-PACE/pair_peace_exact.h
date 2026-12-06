/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Contributing author: Flynn Walsh
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(peace/exact,PairPEACEExact);
// clang-format on
#else

#ifndef LMP_PAIR_PEACE_EXACT_H
#define LMP_PAIR_PEACE_EXACT_H

#include "pair_peace.h"

namespace LAMMPS_NS {

class PairPEACEExact : public PairPEACE {
 public:
  PairPEACEExact(class LAMMPS *);

  void *extract(const char *, int &) override;
  void ComputeExactEnergy(int **, int, double *);
};
}    // namespace LAMMPS_NS

#endif
#endif
