#!/usr/bin/env python
"""Compare full and translation-reduced neutral singlet kLASSI for an H2 ring."""

import numpy as np
from pyscf.pbc import gto, scf

from mrh.my_pyscf.pbc import mcscf


cell = gto.Cell()
cell.a = np.diag([2.8, 10., 10.])
cell.atom = 'H 0 0 0; H 1.4 0 0'
cell.basis = 'sto-3g'
cell.ke_cutoff = 20
cell.precision = 1e-8
cell.verbose = 0
cell.build()

kmesh = (3, 1, 1)
kpts = cell.make_kpts(kmesh, wrap_around=True)
kmf = scf.KRHF(cell, kpts=kpts).density_fit()
kmf.exxdiv = None
kmf.kernel()
if not kmf.converged:
    raise RuntimeError('KRHF did not converge')

neutral = mcscf.KLASCI(kmf, 2, (1, 1), kmesh=kmesh)
mo = neutral.localize_init_guess(['H 1s'], mo_coeff=np.asarray(kmf.mo_coeff))
neutral.kernel(mo)

full = mcscf.KLASSINeutralCT(neutral)
reduced = mcscf.KLASSINeutralCT(neutral, trans_symm=True)
full.kernel()
reduced.kernel()
np.testing.assert_allclose(full.e_tot, reduced.e_tot, rtol=0, atol=1e-8)

print(f'Neutral LAS energy (Ha/cell)      {neutral.e_tot.real:.12f}')
print(f'Neutral LAS+CT energy (Ha/cell)   {full.e_tot[0]:.12f}')
print(f'Full basis dimension              {full.ham.shape[0]}')
print(f'Independent CT solves            {len(full.ct_states)} full, '
      f'{len(reduced.ct_states)} with translation')
for block in reduced.k_results:
    print(f"K = {block['scaled_k']}  dimension = {block['ham'].shape[0]}")
