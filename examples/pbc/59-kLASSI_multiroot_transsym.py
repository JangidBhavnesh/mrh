#!/usr/bin/env python
"""Charged k-LASSI and k-LASSI-PDFT with several local roots per cell.

With nroots=N, KLASSITransSymm uses the N lowest CI roots of the charged cell. The
CI vectors of all other cells are optimized for the lowest root and then frozen. All
roots are translated to every cell and mix, so every momentum has N states: N hole
bands for charge=+1 and N electron bands for charge=-1.

N cannot exceed the number of CSFs of the charged cell (two in this example). If the
highest root is degenerate, include the whole degenerate set.
"""

# Author: Bhavnesh Jangid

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
nroots = 2
kmf = scf.KRHF(cell, kpts=cell.make_kpts(kmesh, wrap_around=True)).density_fit()
kmf.exxdiv = None
kmf.kernel()

# Neutral k-LASSCF orbitals, with one CI vector for all cells
mo_avas = np.asarray(avas.kernel(kmf, ["H 1s"], minao=cell.basis)[2])
neutral = mcscf.KLASSCF(kmf, 2, (1, 1), kmesh=kmesh, trans_sym=True)
neutral.kernel(neutral.localize_init_guess(["H 1s"], mo_coeff=mo_avas))
if not neutral.converged:
    raise RuntimeError("Neutral k-LASSCF did not converge")
neutral_pdft = mcpdft.KLASSCF(neutral, "tPBE", grids_level=2)
e_neutral = neutral_pdft.compute_pdft_energy_()[0]

for charge, name in ((+1, "N-1"), (-1, "N+1")):
    single = mcscf.KLASSITransSymm(neutral, charge=charge)
    single.kernel()
    lsi = mcscf.KLASSITransSymm(neutral, charge=charge, nroots=nroots)
    lsi.kernel()
    pdft = mcpdft.KLASSI(lsi, "tPBE", grids_level=2)
    sectors = pdft.kernel()[2]

    print(f"\n{name}: energies by total momentum (Ha/cell)")
    print(f"{'K (scaled)':>10s} {'root':>5s} {'k-LASSI, 1 root':>18s} "
          f"{f'k-LASSI, {nroots} roots':>18s} {'tPBE':>18s}")
    for one, block, sector in zip(single.kernel_kpts(), lsi.k_results, sectors):
        # More roots can only lower the lowest energy.
        assert block["e_tot"][0] < one["e_tot"][0] + 1e-9
        for root in range(nroots):
            first = f"{one['e_tot'][0]:18.10f}" if root == 0 else " " * 18
            print(f"{block['scaled_k'][0]:10.4f} {root:5d} {first} "
                  f"{block['e_tot'][root]:18.10f} {sector['e_tot'][root]:18.10f}")

    # Quasiparticle bands: E(N) - E(N-1) or E(N+1) - E(N) of the supercell. The band
    # momentum is that of the hole or electron. Roots are in k-LASSI energy order.
    print(f"{name}: tPBE bands (eV), in the order of K above")
    for root in range(nroots):
        bands = pdft.band_energies(e_neutral, root=root)
        print(f"  root {root}: " + "  ".join(
            f"{band['energy'] * HARTREE2EV:9.4f}" for band in bands))
