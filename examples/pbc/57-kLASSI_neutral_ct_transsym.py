#!/usr/bin/env python
"""Neutral k-LASSI with charge-transfer states, without the full integrals.

KLASSINeutralCTTransSymm mixes the neutral k-LAS state with singlet states in which
one electron moved to a neighboring cell. It gives the results of
KLASSINeutralCT(trans_symm=True) but never builds the (nk*ncas)**4 integrals. It can
start directly from a k-LASSCF(trans_sym=True) calculation.

This example compares both on an H2 chain, for every total momentum.
"""

# Author: Bhavnesh Jangid

import numpy as np
from pyscf import lib
from pyscf.pbc import gto, scf

from mrh.my_pyscf.pbc import mcscf

cell = gto.Cell()
cell.a = np.diag([2.8, 10.0, 10.0])
cell.atom = "H 0 0 0; H 1.0 0 0"
cell.basis = "sto-3g"
cell.unit = "Angstrom"
cell.precision = 1e-8
cell.ke_cutoff = 20
cell.verbose = lib.logger.WARN
cell.build()

kmesh = (4, 1, 1)
kmf = scf.KRHF(cell, kpts=cell.make_kpts(kmesh, wrap_around=True)).density_fit()
kmf.exxdiv = None
kmf.kernel()

# Neutral k-LASSCF state, with one CI vector for all cells
neutral = mcscf.KLASSCF(kmf, 2, (1, 1), kmesh=kmesh, trans_sym=True)
neutral.kernel(neutral.localize_init_guess(["H 1s"], mo_coeff=np.asarray(kmf.mo_coeff)))
if not neutral.converged:
    raise RuntimeError("Neutral k-LASSCF did not converge")
lsi = mcscf.KLASSINeutralCTTransSymm(neutral)
lsi.kernel()

# Reference with the full integrals, in the same orbitals
reference = mcscf.KLASCI(kmf, 2, (1, 1), kmesh=kmesh)
reference.kernel(neutral.mo_coeff.copy(), ci0=neutral.ci)
full = mcscf.KLASSINeutralCT(reference, trans_symm=True)
full.kernel()

print(f"Neutral k-LASSCF energy (Ha/cell): {neutral.e_tot.real:.10f}")
print(f"With charge-transfer states:       {lsi.e_tot[0]:.10f}")
print("\nLowest energy for each total momentum (Ha/cell)")
print(f"{'K (scaled)':>12s}  {'New class':>16s}  {'KLASSINeutralCT':>16s}")
for new, old in zip(lsi.k_results, full.k_results):
    print(f"{new['scaled_k'][0]:12.4f}  {new['e_tot'][0]:16.10f}  {old['e_tot'][0]:16.10f}")
np.testing.assert_allclose(lsi.e_tot, full.e_tot, atol=1e-7, rtol=0)
