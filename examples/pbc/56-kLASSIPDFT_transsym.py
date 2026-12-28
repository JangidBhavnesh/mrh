#!/usr/bin/env python
"""kLASSI-PDFT bands without the active 2-RDM or the full integrals.

mcpdft.KLASSI on a KLASSITransSymm object computes the on-top pair density from
one-cell tensors. All momenta share these tensors, so one pass over the grid gives
the whole band. The example compares tPBE and tPBE0 with the original route, which
builds the full (nk*ncas)**4 active 2-RDM of every state.

Fully translated functionals (ftPBE) are not available at k-points.
"""

# Author: Bhavnesh Jangid

import time

import numpy as np
from pyscf import lib
from pyscf.pbc import gto, scf

from mrh.my_pyscf.pbc import mcpdft, mcscf
from mrh.my_pyscf.pbc.mcscf import avas

cell = gto.Cell()
cell.a = np.diag([3.0, 10.0, 10.0])
cell.atom = "H 0 0 0; H 0.74 0 0"
cell.basis = "6-31g"
cell.unit = "Angstrom"
cell.precision = 1e-8
cell.ke_cutoff = 30
cell.verbose = lib.logger.WARN
cell.build()

kmesh = (4, 1, 1)
kmf = scf.KRHF(cell, kpts=cell.make_kpts(kmesh, wrap_around=True)).density_fit()
kmf.exxdiv = None
kmf.kernel()

# Neutral k-LASSCF orbitals, with one CI vector for all cells
mo_avas = np.asarray(avas.kernel(kmf, ["H 1s"], minao=cell.basis)[2])
neutral = mcscf.KLASSCF(kmf, 2, (1, 1), kmesh=kmesh, trans_sym=True)
neutral.kernel(neutral.localize_init_guess(["H 1s"], mo_coeff=mo_avas))
if not neutral.converged:
    raise RuntimeError("Neutral k-LASSCF did not converge")

# One hole in the supercell. The reference needs the class with full integrals.
hole = mcscf.KLASSITransSymm(neutral, charge=+1)
hole.kernel()

reference = mcscf.KLASSCF(kmf, 2, (1, 1), kmesh=kmesh)
reference.mo_coeff = neutral.mo_coeff
hole_full = mcscf.KLASSI(reference, charge=+1, trans_symm=True)
hole_full.kernel()

for functional in ("tPBE", "tPBE0"):
    energies, seconds = [], []
    for lsi in (hole, hole_full):
        start = time.time()
        pdft = mcpdft.KLASSI(lsi, functional, grids_level=2)
        energies.append(pdft.kernel()[0])
        seconds.append(time.time() - start)
    print(f"\n{functional}: energies by total momentum (Ha/cell)")
    print(f"{'K (scaled)':>12s}  {'KLASSITransSymm':>18s}  {'KLASSI':>18s}")
    for block, new, old in zip(hole.k_results, *energies):
        print(f"{block['scaled_k'][0]:12.4f}  {new:18.12f}  {old:18.12f}")
    print(f"Time: {seconds[0]:.1f} s and {seconds[1]:.1f} s")
    np.testing.assert_allclose(energies[0], energies[1], atol=1e-8, rtol=0)
