#!/usr/bin/env python
"""Charged k-LASSI bands without the full active-space integrals.

KLASSI(trans_symm=True) solves one charged LASCI state and translates it, but
still builds all (nk*ncas)**4 two-electron integrals. KLASSITransSymm needs only
2 * nk**2 * ncas**4 of them and gives the same energies. It can start directly
from a k-LASSCF(trans_sym=True) calculation, so no step needs the full tensor.

This example runs both on an H2 chain and compares every momentum block.

The active 2-RDM is not available in KLASSITransSymm; use KLASSI for it. See example
56 for kLASSI-PDFT and example 57 for neutral charge-transfer states.
"""

# Author: Bhavnesh Jangid

import numpy as np
from pyscf import lib
from pyscf.pbc import gto, scf

from mrh.my_pyscf.pbc import mcscf
from mrh.my_pyscf.pbc.mcscf import avas

# Neutral mean field. The translation-symmetric k-LASSCF needs exxdiv = None.
cell = gto.Cell()
cell.a = np.diag([3.0, 10.0, 10.0])
cell.atom = "H 0 0 0; H 0.74 0 0"
cell.basis = "6-31g"
cell.unit = "Angstrom"
cell.precision = 1e-8
cell.ke_cutoff = 30
cell.verbose = lib.logger.NOTE
cell.build()

kmesh = (4, 1, 1)
nkpts = int(np.prod(kmesh))
kmf = scf.KRHF(cell, kpts=cell.make_kpts(kmesh, wrap_around=True)).density_fit()
kmf.exxdiv = None
kmf.kernel()

# Neutral k-LASSCF orbitals, with one CI vector for all cells.
mo_avas = np.asarray(avas.kernel(kmf, ["H 1s"], minao=cell.basis)[2])
neutral = mcscf.KLASSCF(kmf, 2, (1, 1), kmesh=kmesh, trans_sym=True)
neutral.kernel(neutral.localize_init_guess(["H 1s"], mo_coeff=mo_avas))
if not neutral.converged:
    raise RuntimeError("Neutral k-LASSCF did not converge")

# The reference calculation needs the k-LASSCF class with full integrals.
reference = mcscf.KLASSCF(kmf, 2, (1, 1), kmesh=kmesh)
reference.mo_coeff = neutral.mo_coeff

# Charge +1 is one hole and charge -1 is one added electron in the supercell.
e_gap = {}
for charge in (+1, -1):
    lsi = mcscf.KLASSITransSymm(neutral, charge=charge)
    lsi.kernel()
    results = lsi.kernel_kpts()
    e_gap[charge] = nkpts * (lsi.e_tot[0] - neutral.e_tot.real)

    full = mcscf.KLASSI(reference, charge=charge, trans_symm=True)
    full.kernel()

    print(f"\nCharge {charge:+d}: energies by total momentum (Ha/cell)")
    print(f"{'K (scaled)':>12s}  {'KLASSITransSymm':>18s}  {'KLASSI':>18s}")
    for new, old in zip(results, full.kernel_kpts()):
        print(f"{new['scaled_k'][0]:12.4f}  {new['e_tot'][0]:18.12f}  {old['e_tot'][0]:18.12f}")
        np.testing.assert_allclose(new["e_tot"], old["e_tot"], atol=1e-8, rtol=0)

print(f"\nLowest ionization energy: {e_gap[+1]:.8f} Ha")
print(f"Largest electron affinity: {-e_gap[-1]:.8f} Ha")
print(f"Band gap: {e_gap[+1] + e_gap[-1]:.8f} Ha")
