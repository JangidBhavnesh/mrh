#!/usr/bin/env python

import unittest
from itertools import product
from unittest.mock import Mock, patch

import numpy as np
from scipy import linalg

from pyscf.fci import cistring
from pyscf.pbc import gto, scf
from pyscf.pbc.lib import kpts_helper

from mrh.my_pyscf.pbc import mcscf
from mrh.my_pyscf.pbc.mcscf import avas, mc_ao2mo_opt
from mrh.my_pyscf.pbc.mcscf.klasci import PBCLASCIChargedTransSymm
from mrh.my_pyscf.pbc.mcscf.klassi_transsym import (
    CellPairERIs, CellPairProductStateFCISolver, PBCLASCIChargedCellPair,
)
from mrh.my_pyscf.pbc.mcscf.productstate import ImpureProductStateFCISolver

# Author: Bhavnesh Jangid

# Test-1: The two-cell integrals equal the matching blocks of get_h2cas on a 1D
#         and a 2D mesh, with complex orbitals. Other blocks are refused.
# Test-2: The momentum sums equal brute-force sums, also for DF rows with
#         negative sign.
# Test-3: For random complex CI vectors, the mean field, the constant, the energy
#         and the CI gradient of the product-state solver equal the full ones.
# Test-4: Charged k-LASCI gives the energy and translated states of the full
#         class without calling its integral code, also with core orbitals.


def make_n2(kmesh=(3, 1, 1)):
    """N2 with four active pi orbitals and five core orbitals per cell."""
    cell = gto.Cell()
    cell.a = np.diag([4.0, 10.0, 10.0])
    cell.atom = "N 0 0 0; N 1.2 0 0"
    cell.basis = "sto-3g"
    cell.unit = "Angstrom"
    cell.precision = 1e-8
    cell.ke_cutoff = 20
    cell.verbose = 0
    cell.build()
    kmf = scf.KRHF(cell, kpts=cell.make_kpts(kmesh, wrap_around=True)).density_fit()
    kmf.exxdiv = None
    kmf.kernel()
    labels = ["N 2py", "N 2pz"]
    las = mcscf.KLASCI(kmf, 4, (2, 2), kmesh=kmesh)
    las.mo_coeff = np.asarray(las.localize_init_guess(labels, mo_coeff=np.asarray(
        avas.kernel(kmf, labels, minao=cell.basis)[2])), dtype=complex)
    las.max_cycle_macro = 200
    return las


def full_tensor_blocked():
    """Make every route to the full active-space integrals fail."""
    return patch.multiple(
        mc_ao2mo_opt, build_cas_eris=Mock(side_effect=AssertionError("full ERIs")),
        transform_eri_kpts_to_wannier=Mock(side_effect=AssertionError("full ERIs")))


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


las_1d = las_2d = las_n2 = None


def setUpModule():
    global las_1d, las_2d, las_n2
    las_1d = make_las((3, 1, 1))
    las_2d = make_las((2, 3, 1))
    las_n2 = make_n2()


def tearDownModule():
    global las_1d, las_2d, las_n2
    del las_1d, las_2d, las_n2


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

    def charged_pair(self, las, charge):
        """The same charged calculation with full and two-cell integrals."""
        options = dict(ncore=las.ncore, kmesh=las.kmesh, charge=charge)
        states = [cls(las._scf, las.ncas, las.nelecas, **options)
                  for cls in (PBCLASCIChargedTransSymm, PBCLASCIChargedCellPair)]
        for state in states:
            state.mo_coeff = las.mo_coeff.copy()
            state.max_cycle_macro = 200
        return states

    def test_product_state_solver(self):
        rng = np.random.default_rng(11)
        for las, charge in ((las_2d, 1), (las_n2, -1)):
            full, state = self.charged_pair(las, charge)
            h1, _ = full.h1e_for_cas(mo_coeff=full.mo_coeff)
            norb, nelec = full.ncas_sub, full.nelecas_sub
            ci = []
            for box, no, ne in zip(full.fciboxes, norb, nelec):
                solver = box.fcisolvers[0]
                solver.norb, solver.nelec = no, tuple(ne)
                solver.check_transformer_cache()
                x = rng.standard_normal((2, solver.transformer.ncsf))
                c = solver.transformer.vec_csf2det(x[0]) + 1j * solver.transformer.vec_csf2det(x[1])
                shape = [cistring.num_strings(no, n) for n in ne]
                ci.append(np.asarray(c).reshape(1, *shape) / np.linalg.norm(c))
            results = []
            for cls, h2 in ((ImpureProductStateFCISolver, full.get_h2cas(full.mo_coeff)),
                            (CellPairProductStateFCISolver, CellPairERIs(state))):
                solver = cls([box.fcisolvers[0] for box in full.fciboxes],
                             lweights=[[1.]] * full.nfrags, stdout=las.stdout)
                h1eff, h0eff, _ = solver.project_hfrag(h1, h2, ci, norb, nelec, ecore=1.3)
                results.append((
                    np.asarray(h1eff), np.asarray(h0eff),
                    solver.energy_elec(h1, h2, ci, norb, nelec, ecore=1.3),
                    solver._get_grad(h1eff, h2, [c[0] for c in ci], norb, nelec)))
            self.assertGreater(np.max(abs(results[0][3])), 1e-2)
            for actual, expected in zip(results[1], results[0]):
                np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
            with self.assertRaisesRegex(NotImplementedError, "2-RDM"):
                solver.make_rdm2(ci, norb, nelec)

    def test_charged_klasci(self):
        for las, charge in ((las_1d, 1), (las_2d, -1), (las_n2, 1), (las_n2, -1)):
            with self.subTest(nelecas=las.nelecas, charge=charge):
                full, state = self.charged_pair(las, charge)
                full.kernel()
                np.testing.assert_allclose(
                    state.h1e_for_las(ci=full.ci), full.h1e_for_las(ci=full.ci),
                    atol=1e-7, rtol=0)
                guesses = [las.get_init_guess_ci(las.mo_coeff, eri_cas=las.get_h2cas())
                           for las in (state, full)]
                for actual, expected in zip(*guesses):
                    np.testing.assert_allclose(actual[0], expected[0], atol=1e-7, rtol=0)
                with full_tensor_blocked():
                    state.kernel()
                self.assertTrue(full.converged and state.converged)
                self.assertAlmostEqual(state.e_tot, full.e_tot, 9)
                for actual, expected in zip(state.translated_states, full.translated_states):
                    np.testing.assert_array_equal(actual.nelec, expected.nelec)
                    overlap = np.prod([np.vdot(a, b) for a, b in zip(actual.ci, expected.ci)])
                    self.assertAlmostEqual(abs(overlap), 1, 6)
                with self.assertRaisesRegex(NotImplementedError, "make_casdm2"):
                    state.make_casdm2()


if __name__ == "__main__":
    unittest.main()
