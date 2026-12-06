/* ----------------------------------------------------------------------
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
   An extension to PairPEACE that computes exact energy changes for 
   fix langevin/type in the adaptive/exact mdoe
   Contributing author: Flynn Walsh
------------------------------------------------------------------------- */

#include "pair_peace_exact.h"

#include "atom.h"
#include "neigh_list.h"
#include "pair_peace_impl.h"

#include <cstring>

using namespace LAMMPS_NS;
using namespace PEACE;

PairPEACEExact::PairPEACEExact(LAMMPS *lmp) : PairPEACE(lmp) {}

static void peace_exact_energy(Pair *pair, int **trials, int ntrials, double *e)
{
  static_cast<PairPEACEExact *>(pair)->ComputeExactEnergy(trials, ntrials, e);
}

// trials[trial] = [i,k,type]: calculate E_i if atom k is set to type
// return in e[trial]
void PairPEACEExact::ComputeExactEnergy(int **trials, const int ntrials, double *e)
{
  const int *type = atom->type;
  int block[SIMD];
  int itypes[SIMD];
  int jcount[SIMD];
  double energy[SIMD];
  for (int mu = 0; mu < nelements; mu++) {
    int t = 0;
    while (t < ntrials) {
      int count = 0;
      for (; t < ntrials && count < SIMD; t++) {
        const int *trial = trials[t];
        const int itype = trial[1] == trial[0] ? trial[2] : type[trial[0]];
        if (map[itype] == mu) {
          block[count] = t;
          itypes[count++] = itype;
        }
      }
      if (count == 0) break;

      for (int ii = 0; ii < SIMD; ii++) {
        jcount[ii] = 0;
        if (ii < count) {
          const int *trial = trials[block[ii]];
          jcount[ii] = ComputeNeigh(ii, trial[0]);
          for (int kk = 0; kk < jcount[ii]; kk++)
            if (nearest[ii][kk] == trial[1]) {
              neigh_mu[ii][kk] = map[trial[2]];
            }
        }
        switch (lmax) {
          case 2: ComputeAi<2>(ii, jcount[ii]); break;
          case 3: ComputeAi<3>(ii, jcount[ii]); break;
          case 4: ComputeAi<4>(ii, jcount[ii]); break;
          case 5: ComputeAi<5>(ii, jcount[ii]); break;
        }
      }
      ComputeForwardMix();

      memset(rho, 0, ndensity * SIMD * sizeof(double));
      for (int ipoly = 0; ipoly < npolys; ipoly++) {
        const int order = poly_order[ipoly];
        const int term_first = poly_term_first[ipoly];
        const int nterms = poly_term_first[ipoly + 1] - term_first;
        const double *cgs = &poly_cgs[term_first];
        const int *ms = poly_ms[term_first];
        double B[SIMD];
        switch (order) {
          case 1: evaluate_polynomial_1(a, SIMD, cgs, ms, B); break;
          case 2: evaluate_polynomial_2(a, SIMD, cgs, ms, nterms, B); break;
          case 3: evaluate_polynomial_3(a, SIMD, poly_a_first[ipoly], poly_ls[ipoly], cgs, ms, nterms, B); break;
          case 4: evaluate_polynomial_4(a, SIMD, poly_a_first[ipoly], poly_ls[ipoly], cgs, ms, nterms, B); break;
        }
        const double *icoeffs = coeffs[mu][ipoly];
#pragma clang loop vectorize(disable)
        for (int p = 0; p < ndensity; p++) {
          const double coeff = icoeffs[p];
          for (int ii = 0; ii < SIMD; ii++)
            rho[p * SIMD + ii] += B[ii] * coeff;
        }
      }
      for (int ii = 0; ii < SIMD; ii++)
        energy[ii] = E0[mu];
      fs_embedding(&fs_params[0][0], ndensity, rho, SIMD, energy);

      for (int ii = 0; ii < count; ii++) {
        double ei = scale[itypes[ii]][itypes[ii]] * energy[ii];
        if (subtract_zbl)
          for (int kk = 0; kk < jcount[ii]; kk++) {
            double ezbl;
            zbl_pair(&zbl_splines[0][0][0], nelements, mu, neigh_mu[ii][kk], nbins, rnorms[ii][kk], rln_dr_inv, ezbl);
            ei += ezbl;
          }
        e[block[ii]] = ei;
      }
    }
  }
}

void *PairPEACEExact::extract(const char *str, int &dim)
{
  if (strcmp(str, "exact_energy") == 0) {
    dim = 0;
    return reinterpret_cast<void *>(&peace_exact_energy);
  }
  return PairPEACE::extract(str, dim);
}
