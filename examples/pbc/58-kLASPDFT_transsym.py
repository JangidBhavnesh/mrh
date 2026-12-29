#!/usr/bin/env python
"""k-LAS-PDFT for a translation-symmetric k-LASSCF reference.

mcpdft.KLASSCF on a KLASSCF(..., trans_sym=True) object needs only the RDMs and the
integrals of one cell. The example compares it with the original route, which builds
the full (nk*ncas)**4 active 2-RDM, and then computes the tPBE and tPBE0 quasiparticle
gap from the neutral and charged PDFT energies.

Fully translated functionals (ftPBE) are not available at k-points.
"""

# Author: Bhavnesh Jangid

import time

import numpy as np
from pyscf import lib
from pyscf.data.nist import HARTREE2EV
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
nk = np.prod(kmesh)
kmf = scf.KRHF(cell, kpts=cell.make_kpts(kmesh, wrap_around=True)).density_fit()
kmf.exxdiv = None
kmf.kernel()

mo_avas = np.asarray(avas.kernel(kmf, ["H 1s"], minao=cell.basis)[2])
neutral = mcscf.KLASSCF(kmf, 2, (1, 1), kmesh=kmesh, trans_sym=True)
neutral.kernel(neutral.localize_init_guess(["H 1s"], mo_coeff=mo_avas))
if not neutral.converged:
    raise RuntimeError("Neutral k-LASSCF did not converge")

# The same wave function in the class with the full tensors
reference = mcscf.KLASSCF(kmf, 2, (1, 1), kmesh=kmesh)
reference.mo_coeff, reference.ci = neutral.mo_coeff, neutral.ci
reference.e_tot = neutral.e_tot

# One hole and one electron in the supercell, in the neutral orbitals
charged = {}
for charge in (+1, -1):
    charged[charge] = mcscf.KLASSITransSymm(neutral, charge=charge)
    charged[charge].kernel()

for functional in ("tPBE", "tPBE0"):
    energies, seconds = [], []
    for las in (neutral, reference):
        start = time.time()
        pdft = mcpdft.KLASSCF(las, functional, grids_level=2)
        pdft.kernel()
        energies.append((pdft.e_tot, pdft.e_ot))
        seconds.append(time.time() - start)
    print(f"\n{functional} (Ha/cell)      {'E_tot':>18s}  {'E_ot':>18s}")
    for label, (e_tot, e_ot), t in zip(("trans_sym=True", "full 2-RDM"), energies, seconds):
        print(f"  {label:20s} {e_tot:18.12f}  {e_ot:18.12f}   {t:.1f} s")
    np.testing.assert_allclose(energies[0], energies[1], atol=1e-8, rtol=0)

    # Energies are per cell, so a supercell with one charge has nk times as much.
    hole, electron = (
        min(mcpdft.KLASSI(charged[charge], functional, grids_level=2).kernel()[0])
        for charge in (+1, -1))
    gap = nk * (hole + electron - 2 * energies[0][0])
    print(f"  Quasiparticle gap: {gap * HARTREE2EV:.4f} eV")
