#!/usr/bin/env python

import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import linalg

from pyscf.pbc import gto, scf
from pyscf.pbc.lib import kpts_helper

from mrh.my_pyscf.pbc import mcscf
from mrh.my_pyscf.pbc.mcscf import mc_ao2mo_opt
from mrh.my_pyscf.pbc.mcscf.klassi_transsym import CellPairERIs

# Author: Bhavnesh Jangid

# Test-1: The two-cell integrals equal the matching blocks of get_h2cas on a 1D
#         and a 2D mesh, with complex orbitals. Other blocks are refused.
# Test-2: The momentum sums equal brute-force sums, also for DF rows with
#         negative sign.


def make_las(kmesh, seed=None):
    """H2 (1D: 3 A chain, 2D: tilted sheet) with localized or mixed orbitals."""
    cell = gto.Cell()
    cell.a = np.diag([3.0, 10.0 if kmesh[1] == 1 else 3.4, 10.0])
    cell.atom = "H 0 0 0; H 0.7 0.2 0"
    cell.basis = "sto-3g"
    cell.unit = "Angstrom"
    cell.precision = 1e-8
    cell.ke_cutoff = 20
    cell.verbose = 0
    cell.build()
    kmf = scf.KRHF(cell, kpts=cell.make_kpts(kmesh, wrap_around=True)).density_fit()
    kmf.exxdiv = None
    kmf.max_cycle = 0
    kmf.kernel()
    las = mcscf.KLASCI(kmf, 2, (1, 1), kmesh=kmesh)
    las.mo_coeff = np.asarray(las.localize_init_guess(
        ["H 1s"], mo_coeff=np.asarray(kmf.mo_coeff)), dtype=complex)
    if seed is not None:
        rng = np.random.default_rng(seed)
        for k, c in enumerate(las.mo_coeff):
            x = rng.standard_normal((2,) + (c.shape[1],) * 2)
            x = x[0] + 1j * x[1]
            las.mo_coeff[k] = c @ linalg.expm(0.2 * (x - x.conj().T))
    return las


las_1d = las_2d = None


def setUpModule():
    global las_1d, las_2d
    las_1d = make_las((3, 1, 1))
    las_2d = make_las((2, 3, 1))


def tearDownModule():
    global las_1d, las_2d
    del las_1d, las_2d


class KnownValues(unittest.TestCase):

    def test_cell_pair_integrals(self):
        for las in (las_1d, las_2d, make_las((4, 1, 1), seed=3)):
            nk, n = las.nkpts, las.ncas
            h2 = las.get_h2cas(las.mo_coeff).reshape((nk, n) * 4)
            eris = CellPairERIs(las)
            for c, a in product(range(nk), repeat=2):
                coulomb, exchange = eris.coulomb(c, a), eris.exchange(c, a)
                for f in range(nk):
                    np.testing.assert_allclose(
                        coulomb[f], h2[c, :, a, :, f, :, f], atol=1e-11, rtol=0)
                    np.testing.assert_allclose(
                        exchange[f], h2[c, :, f, :, f, :, a], atol=1e-11, rtol=0)
            cell = slice(n, 2 * n)
            np.testing.assert_allclose(eris[cell, cell, cell, cell],
                                       h2[1, :, 1, :, 1, :, 1], atol=1e-11, rtol=0)
            other = slice(0, n)
            for slices in ((cell, cell, other, other), (cell,) * 3, cell,
                           (slice(1, 1 + n),) * 4, (slice(nk * n, nk * n + n),) * 4):
                with self.assertRaisesRegex(NotImplementedError, "one cell"):
                    eris[slices]

    def test_momentum_sums(self):
        las = las_2d
        nk, n, naux = las.nkpts, las.ncas, 5
        kconserv = kpts_helper.get_kconserv(las.cell, las.kpts)
        rng = np.random.default_rng(7)
        factors = (rng.standard_normal((nk, nk, naux, n, n))
                   + 1j * rng.standard_normal((nk, nk, naux, n, n)))
        sign = np.array([1, 1, 1, 1, -1])
        seen = []

        def iterate(mydf, mo, kpts, workspace, mo_right=None, pairs=None):
            for pair in pairs:
                seen.append(pair)
                # Two blocks per pair, as from sr_loop
                yield pair, factors[pair][:4], 1
                yield pair, factors[pair][4:], -1

        with patch.object(mc_ao2mo_opt, "_iter_pair_factors", iterate):
            ppaa, paap = mc_ao2mo_opt.build_cell_pair_eris(
                las, las.mo_coeff[:, :, :n], kconserv)
        self.assertEqual(sorted(seen), list(np.ndindex(nk, nk)))
        expected = np.zeros((2,) + ppaa.shape, dtype=complex)
        for k1, k2, k3 in np.ndindex(nk, nk, nk):
            k4 = kconserv[k1, k2, k3]
            eri = np.einsum("L,Lab,Lcd->abcd", sign, factors[k1, k2], factors[k3, k4]) / nk
            expected[0, k1, k2] += eri
            expected[1, k1, k4] += eri
        np.testing.assert_allclose(ppaa, expected[0], atol=1e-12, rtol=0)
        np.testing.assert_allclose(paap, expected[1], atol=1e-12, rtol=0)


if __name__ == "__main__":
    unittest.main()
