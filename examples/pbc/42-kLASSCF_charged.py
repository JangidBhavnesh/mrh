#!/usr/bin/env python
"""Relax the hole and electron separately, then resolve their momenta."""

import argparse

import numpy as np
from pyscf import lib
from pyscf.pbc import gto, scf

from mrh.my_pyscf.pbc import mcscf
from mrh.my_pyscf.pbc.mcscf import avas
from mrh.my_pyscf.pbc.util.klas_to_las import unpack_klas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nk", type=int, default=3, help="Number of k-points")
    parser.add_argument("--ref-cell", type=int, default=0, help="Cell hosting the local charge")
    parser.add_argument("--supercell", action="store_true",
                        help="Also relax the localized states with supercell LASSCF")
    args = parser.parse_args()
    if args.nk < 1 or not 0 <= args.ref_cell < args.nk:
        parser.error("require nk >= 1 and 0 <= ref-cell < nk")

    cell = gto.Cell()
    cell.a = np.diag([3.0, 10.0, 10.0])
    cell.atom = "H 0 0 0; H 0.74 0 0"
    cell.basis = "6-31g"
    cell.unit = "Angstrom"
    cell.precision = 1e-8
    cell.verbose = lib.logger.INFO
    cell.build()

    kmesh = (args.nk, 1, 1)
    kmf = scf.KRHF(cell, cell.make_kpts(kmesh, wrap_around=True)).density_fit()
    kmf.exxdiv = None
    kmf.kernel()
    if not kmf.converged:
        raise RuntimeError("k-RHF did not converge")

    labels = ["H 1s"]
    mo_avas = np.asarray(avas.kernel(kmf, labels, minao=cell.basis)[2])
    if args.nk == 1:
        mo_avas = mo_avas[None, :, :]
    neutral = mcscf.KLASSCF(kmf, 2, (1, 1), kmesh=kmesh)
    mo_guess = neutral.localize_init_guess(labels, mo_coeff=mo_avas,
                                           stabilize_virtuals=True)
    neutral.kernel(mo_guess)
    if not neutral.converged:
        raise RuntimeError("Neutral k-LASSCF did not converge")

    band_edges = {}
    for charge in (1, -1):
        options = dict(kmesh=kmesh, charge=charge, ref_cell=args.ref_cell)
        fixed = mcscf.KLASCI(kmf, 2, (1, 1), **options)
        fixed.kernel(neutral.mo_coeff.copy())
        if not fixed.converged:
            raise RuntimeError(f"Fixed-orbital charge {charge:+d} did not converge")

        relaxed = mcscf.KLASSCF(kmf, 2, (1, 1), **options)
        relaxed.max_cycle_macro = 100
        relaxed.kernel(fixed.mo_coeff.copy(), ci0=fixed.ci)
        if not relaxed.converged:
            raise RuntimeError(f"Charge {charge:+d} k-LASSCF did not converge")

        si = mcscf.KLASSI(relaxed)
        si.kernel()
        sectors = si.kernel_kpts()
        band_edges[charge] = min(energy for sector in sectors
                                 for energy in sector["e_tot_supercell"])

        print(f"\nCharge {charge:+d} energies (Ha per supercell)")
        print(f"  Fixed-orbital k-LASCI   {args.nk * fixed.e_tot.real: .12f}")
        print(f"  Localized k-LASSCF      {args.nk * relaxed.e_tot.real: .12f}")
        print(f"  Lowest k-LASSI root    {band_edges[charge]: .12f}")
        if args.supercell:
            mo, _, ci, las = unpack_klas(relaxed)
            print(f"  Mapped supercell LAS   {las.e_tot: .12f}")
            las.kernel(mo_coeff=mo, ci0=ci)
            if not las.converged:
                raise RuntimeError(f"Charge {charge:+d} supercell LASSCF did not converge")
            print(f"  Full supercell LASSCF  {las.e_tot: .12f}")

    e_neutral = args.nk * neutral.e_tot.real
    print(f"\nIP from relaxed hole orbitals     {band_edges[1] - e_neutral: .12f} Ha")
    print(f"EA from relaxed electron orbitals {e_neutral - band_edges[-1]: .12f} Ha")


if __name__ == "__main__":
    main()
