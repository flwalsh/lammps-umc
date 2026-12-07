.. index:: fix umc

fix umc command
===============

Syntax
""""""

.. code-block:: LAMMPS

   fix ID group-ID umc T seed tc keyword values ...

* ID, group-ID are documented in :doc:`fix <fix>` command
* umc = style name of this fix command
* T = temperature (temperature units)
* seed = random # seed (positive integer)
* tc = length of a canonical trajectory (timesteps)
* zero or more keyword/value pairs may be appended
* keyword = *mu* or *muend* or *trials* or *gc* or *sgc* or *iso* or *aniso* or *cap* or *pair_style* or *print* or *dump* or *revtest*

  .. parsed-literal::

       *mu* values = mu1 ... muN
         mui = chemical potential of real species i (energy units) or NULL
       *gc* values = fict-group-ID pgc tgc Tins Tdel
         fict-group-ID = group ID of fictitious particles
         pgc = probability of an inseriton/deletion
         tgc = timesteps of trial trajectory (>0)
         Tins = insertion bias temperature
         Tdel = deletion bias temperature
       *sgc* values = psgc tsgc Tsgc
         psgc = probability of sgc-style swap move
         tsgc = length of trial trajectory (0 for direct swaps)
         Tsgc = selection bias temperature or NULL
       *iso* values = piso isomax P
         piso = probability of isotropic bulk volume trial
         isomax = maximum change in each cell direction
         P = hydrostatic pressure
       *aniso* values = paniso anisomax P
         paniso = probability of bulk volume trial on one axis
         anisomax = maximum change in cell along axis
         P = pressure on each axis
       *cap* values = lo-group-ID hi-group-ID pxycap xycapmax pzcap zcapmax P
         lo-group-ID = group ID of frozen "base"
         hi-group-ID = group ID of floating "cap"
         pxycap = probability of trial moving cap in plane (x-y)
         xycapmax = max distance of in-plane cap trial
         pzcap = probability of trail moving cap normal to plane (z)
         zcapmax = max distance of normal trial
         P = pressure in z direction
       *pair_style* value = style
         style = the pair_style e.g. eam or pace
       *print* values = N file string
         N = number of MC trials between printing
         file = file for printing
         string = what to print
       *dump* value = dump-ID
         dump-ID = ID of dump to override

Examples
""""""""

.. code-block:: LAMMPS

   fix MC Real umc ${T} ${seed} ${tc} sgc ${psgc} ${tsgc} ${Tsgc} gc Fict ${pgc} ${tgc} ${Tins} ${Tdel} mu ${mus} pair_style ${pair_style} cap Base Cap ${pxy} ${rxy} ${pz} ${rz} ${P} dump MCdump print 1 ${name}.dat "$(step) ${T} ${mus} $(v_MC_N1) $(v_MC_N2) $(v_MC_V:%.3f) $(v_MC_P:%.3f) $(v_MC_U:%.3f) ${MC_A}"

Description
"""""""""""

  The fix group is the initial group of "real" particles. Group membership is modified internally.

  Each trial picks one move with probabilities pc, *pgc*, *psgc*, *piso*, *paniso*, *pxycap*, *pzcap*
  
* pc = 1 - sum of the others, must be >= 0
* MC_move group created internally = fix group + fict group - cap groups

Canonical (MD) moves
^^^^^^^^^^^^^^^^^^^^

* velocities drawn at *T*, *tc* steps of NVE, accept/reject on H
* fix does its own time integration (no fix nve)

Gradual grand-canonical moves (*gc*)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* :ref:`(Walsh1) <Walsh1>`
* insertion / deletion
* fictitious particles in *fict-group-ID* act as reservoir
* *tgc* steps switching lambda 0 -> 1
* *Tins*, *Tdel*
* thermal wavelength Lambda^3 from per-type mass
* biased selection: trial_forward / trial_reverse
* requires atom IDs

Gradual semi-grand-canonical moves (*sgc*)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* :ref:`(Walsh2) <Walsh2>`
* identity change i -> j over *tsgc* steps via bridge type
* *tsgc* = 0 -> instant swap?
* *Tsgc* NULL -> beta_sg = 0
* needs >= 2 species with non-NULL mu

Chemical potentials
^^^^^^^^^^^^^^^^^^^
Note that unlike fix atom/swap and fix sgcmc the chemical potentials do not include an implicit factor of Lambda^3 where Lambda is the de Broglie wavelength, so values will not match one-to-one. This contribution is instead calculated separately.

  Type layout
^^^^^^^^^^^

* N real species = length of *mu* list
* types 1..N = real
* then N fict types if *gc*
* then N(N-1) bridge types (i -> j, i != j) for gradual SGCMC
* ntypes must equal total, else error
* grid printed to log
* bridge types not allowed in initial data file

pair_style hybrid/scaled setup
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Simulations with *tgc* > 0 or *tsgc* > 0 require pair_style hybrid/scaled, with the main pair_style specified by an additional pair argument. This is needed to ramp the values during gradual transformations.

Chemical potential ramp
^^^^^^^^^^^^^^^^^^^^^^^

Chemical potential can also be linearly interpolated from *mu* to *muend* over Ntrials. to *muend*, at point which the simulation end. By default *muend* is NULL and the number of trials is determined from the run length.

Box moves
^^^^^^^^^

* *iso*, *aniso*: volume moves at pressure *P*
* *cap*: slab between lo/hi groups, xy and z moves, cap atoms not integrated
* volume with cap = xprd * yprd * (zcaphi - zcaplo)

Output
^^^^^^

Internal variables can be defined in print-based logs.
* MC_V
* MC_U
* MC_P, MC_Pz
* MC_N<i>, MC_mu<i>
* MC_A = f_ID vector

Regular dumping does not work well because MC should only dump after the end of moves, not in the middle of the trajectories.
When given a dump ID, the *dump* option hijacks that dump to dump on every *tdump* acceptances, where tdump is defined in the original dump.

Fictitious particles and neighbor settings
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To handle the fictitious particles, the fix calls neigh_modify include fix group and neigh_modify exclude group fict fict
It also uses atom_modify first, overriding any existing definition.

----------

Restart, fix_modify, output, run start/stop, minimize info
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

No restart info or fix_modify options.
Returns global vector of length 8

  #. MD trials
  #. MD accepts
  #. GC trials (insert + delete)
  #. GC accepts
  #. SGC trials
  #. SGC accepts
  #. box trials (iso + aniso + xycap + zcap)
  #. box accepts

  The following values are accessible as a global array via compute_array.

  #. N
  #. current mu (NaN for NULL)
  #. stored real-group PE
  #. stored virial trace
  #. stored virial zz
  #. number of real atoms

The fix also creates the following internal computes: keatom, kereal, peatom, pereal, patom, preal
It is not invoked during minimization.

Restrictions
""""""""""""

This fix is part of the MC package.  It is only enabled if LAMMPS was
built with that package.  See the :doc:`Build package <Build_package>`
doc page for more info.

* per-type masses required
* no charges
* atom IDs required for *gc*/*sgc*
* fix group cannot be *all* with *gc*
* *hop* moves disabled
* unequal cutoffs not supported

Related commands
""""""""""""""""

:doc:`fix gcmc <fix_gcmc>`, :doc:`fix atom/swap <fix_atom_swap>`,
:doc:`fix sgcmc <fix_sgcmc>`, :doc:`fix hmc <fix_hmc>`,
:doc:`pair_style hybrid/scaled <pair_hybrid>`

Default
"""""""

* no *gc*, *sgc*, box moves (pc = 1)
* *mu* omitted: N = ntypes, no swap moves
* *trials* = 0 (run to step budget)
* *muend* = *mu*

----------

.. _Walsh1:

**(Walsh1)** F Walsh, B Sadigh, J T McKeown, and T Frolov, Phys. Rev. Lett.
136, 026201 (2026).

.. _Walsh2:

**(Walsh2)** F Walsh and T Frolov, arXiv:2609.34131 (2026).
