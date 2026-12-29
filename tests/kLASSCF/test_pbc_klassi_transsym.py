#!/usr/bin/env python

import io
import unittest
from itertools import product
from unittest.mock import Mock, patch

import numpy as np
from scipy import linalg

from pyscf.fci import cistring
from pyscf.pbc import gto, scf
from pyscf.pbc.lib import kpts_helper

from mrh.my_pyscf.pbc import mcscf
from mrh.my_pyscf.pbc.mcscf import avas, klassi, mc_ao2mo_opt
from mrh.my_pyscf.pbc.mcscf.klasci import PBCLASCIChargedTransSymm
from mrh.my_pyscf.pbc.mcscf.klassi_transsym import (
    CellPairERIs, CellPairProductStateFCISolver, PBCLASCIChargedCellPair,
    cell_pair_matrix_element,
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
# Test-5: Every matrix element between random complex products equals the full
#         one, with different spectator CI vectors in bra and ket.
# Test-6: KLASSITransSymm gives H, S, energies, spins, 1-RDMs and momentum blocks
#         of KLASSI, for holes and electrons, in 1D and 2D and with core
#         orbitals, without calling the full integral code.
# Test-7: It also agrees with charged states solved independently in every cell.
# Test-8: A kLASSCF(trans_sym=True) reference can be used directly.
# Test-9: A high-spin charged cell gives the same result.
# Test-10: Unsupported options and 2-RDMs raise clear errors.
# Test-11: Several local roots per cell agree with KLASSI, and the lowest energies
#          never rise when roots are added.
# Test-12: They also agree with roots solved independently in every cell.
# Test-13: The local roots are orthonormal, the first one is the charged k-LASCI
#          state, and too many roots are refused.


def make_n2(kmesh=(3, 1, 1)):
    """N2 with four active pi orbitals and five core orbitals per cell.

    The cell is short along y, so that py and pz differ. Otherwise the charge
    could occupy either one and the charged state would not be unique.
    """
    cell = gto.Cell()
    cell.a = np.diag([4.0, 3.5, 10.0])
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
    # Use the same mixing of the active orbitals at every k-point.
    aos = cell.search_ao_label(labels)
    active = slice(las.ncore, las.ncore + 4)
    for c, s in zip(las.mo_coeff, np.asarray(kmf.get_ovlp())):
        u, _, vh = linalg.svd(c[:, active].conj().T @ s[:, aos])
        c[:, active] = c[:, active] @ (u @ vh)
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

    def test_matrix_elements(self):
        rng = np.random.default_rng(23)
        for las, charge in ((las_1d, 1), (las_2d, -1), (las_n2, 1)):
            nk, n = las.nkpts, las.ncas
            nelec = np.empty((nk, nk, 2), dtype=int)
            nelec[:] = las.nelecas
            nelec[np.arange(nk), np.arange(nk), 1] -= charge
            ci = []
            for f in range(nk):
                row = []
                for state in range(nk):
                    shape = [cistring.num_strings(n, m) for m in nelec[f, state]]
                    x = rng.standard_normal((2, *shape))
                    row.append((x[0] + 1j * x[1]) / np.linalg.norm(x))
                ci.append(row)
            ecore, h1, h2 = klassi.ham_2q(las)
            full, _ = klassi._product_matrix_elements(
                h1, h2, ci, las.ncas_sub, nelec, ecore)
            element = cell_pair_matrix_element(h1, CellPairERIs(las), ci, nelec, ecore)
            for bra, ket in ((0, 0), (1, 1), (0, 1), (1, 0), (0, nk - 1), (nk - 1, 1)):
                np.testing.assert_allclose(element(bra, ket), full(bra, ket),
                                           atol=1e-10, rtol=0)

    def check_same(self, actual, expected):
        """Compare two finished calculations with equal gauge of the products."""
        for name in ("ham", "ovlp"):
            a, b = getattr(actual, name), getattr(expected, name)
            if actual.nroots > 1:
                # The phase between two local roots is arbitrary.
                a, b = abs(a), abs(b)
            np.testing.assert_allclose(a, b, atol=1e-8, rtol=0)
        np.testing.assert_allclose(actual.e_tot, expected.e_tot, atol=1e-9, rtol=0)
        np.testing.assert_allclose(actual.s2, expected.s2, atol=1e-9, rtol=0)
        np.testing.assert_array_equal(actual.nelec_frs, expected.nelec_frs)
        for a, b in zip(actual.kernel_kpts(), expected.kernel_kpts()):
            self.assertEqual(a["target_k"], b["target_k"])
            np.testing.assert_allclose(a["e_tot"], b["e_tot"], atol=1e-9, rtol=0)
            for state in range(actual.nroots):
                np.testing.assert_allclose(
                    actual.make_rdm1s(state, si=a["si"]),
                    expected.make_rdm1s(state, si=b["si"]), atol=1e-6, rtol=0)

    def test_matches_klassi(self):
        for las, charge in product((las_1d, las_2d, las_n2), (1, -1)):
            with self.subTest(kmesh=las.kmesh, ncore=las.ncore, charge=charge):
                expected = mcscf.KLASSI(las, charge=charge, trans_symm=True)
                expected.kernel()
                actual = mcscf.KLASSITransSymm(las, charge=charge)
                with full_tensor_blocked():
                    actual.kernel()
                self.assertTrue(actual.converged)
                self.assertIsNone(actual.charged_states[0].eris)
                self.check_same(actual, expected)

    def test_matches_independent_cells(self):
        for charge in (1, -1):
            expected = mcscf.KLASSI(las_1d, charge=charge)
            expected.kernel()
            actual = mcscf.KLASSITransSymm(las_1d, charge=charge)
            actual.verbose = 5  # also checks every element without translation
            actual.stdout = io.StringIO()
            actual.kernel()
            np.testing.assert_allclose(actual.e_tot, expected.e_tot, atol=1e-8, rtol=0)
            for a, b in zip(actual.kernel_kpts(), expected.kernel_kpts()):
                np.testing.assert_allclose(a["e_tot"], b["e_tot"], atol=1e-8, rtol=0)

    def test_translation_symmetric_klasscf_reference(self):
        new, old = (mcscf.KLASSCF(las_1d._scf, 2, (1, 1), kmesh=las_1d.kmesh, **options)
                    for options in ({"trans_sym": True}, {}))
        with full_tensor_blocked():
            new.kernel(las_1d.mo_coeff.copy())
            self.assertTrue(new.converged)
            actual = mcscf.KLASSITransSymm(new, charge=1)
            actual.kernel()
        old.mo_coeff = new.mo_coeff.copy()
        expected = mcscf.KLASSI(old, charge=1, trans_symm=True)
        expected.kernel()
        self.check_same(actual, expected)

    def test_high_spin(self):
        options = dict(charge=1, charged_spin=3, charged_spin_mult=4)
        expected = mcscf.KLASSI(las_n2, trans_symm=True, **options)
        actual = mcscf.KLASSITransSymm(las_n2, **options)
        expected.kernel()
        actual.kernel()
        self.check_same(actual, expected)
        np.testing.assert_allclose(actual.spin_multiplicity, 4, atol=1e-9)

    def check_roots(self, las, nroots, **options):
        single = mcscf.KLASSITransSymm(las, **options)
        single.kernel()
        expected = mcscf.KLASSI(las, trans_symm=True, nroots=nroots, **options)
        expected.kernel()
        actual = mcscf.KLASSITransSymm(las, nroots=nroots, **options)
        with full_tensor_blocked():
            actual.kernel()
        self.check_same(actual, expected)
        self.assertEqual(len(actual.e_tot), nroots * las.nkpts)
        for one, many in zip(single.kernel_kpts(), actual.k_results):
            self.assertEqual(len(many["e_tot"]), nroots)
            self.assertLess(many["e_tot"][0], one["e_tot"][0] + 1e-9)

    def test_roots_h2(self):
        for las, charge in product((las_1d, las_2d), (1, -1)):
            with self.subTest(kmesh=las.kmesh, charge=charge):
                self.check_roots(las, 2, charge=charge)

    def test_roots_n2_hole(self):
        self.check_roots(las_n2, 3, charge=1)

    def test_roots_n2_electron(self):
        self.check_roots(las_n2, 4, charge=-1)

    def test_roots_match_independent_cells(self):
        for charge in (1, -1):
            expected = mcscf.KLASSI(las_1d, charge=charge, nroots=2)
            expected.kernel()
            actual = mcscf.KLASSITransSymm(las_1d, charge=charge, nroots=2)
            actual.verbose = 5  # also checks every element without translation
            actual.stdout = io.StringIO()
            actual.kernel()
            np.testing.assert_allclose(actual.e_tot, expected.e_tot, atol=1e-8, rtol=0)
            np.testing.assert_allclose(actual.s2, expected.s2, atol=1e-8, rtol=0)
            for a, b in zip(actual.kernel_kpts(), expected.kernel_kpts()):
                np.testing.assert_allclose(a["e_tot"], b["e_tot"], atol=1e-8, rtol=0)

    def test_local_roots(self):
        lsi = mcscf.KLASSITransSymm(las_n2, nroots=4)
        lsi.kernel()
        nk = las_n2.nkpts
        vectors = np.array([lsi.ci[0][root * nk].ravel() for root in range(4)])
        np.testing.assert_allclose(vectors.conj() @ vectors.T, np.eye(4), atol=1e-9)
        reference = lsi.charged_states[0]
        self.assertAlmostEqual(abs(np.vdot(vectors[0], reference.ci[0][0])), 1, 6)
        diagonal = lsi.ham.diagonal().real.reshape(4, nk)
        self.assertAlmostEqual(diagonal[0, 0] / nk, reference.e_tot.real, 9)
        self.assertTrue(np.all(np.diff(diagonal[:, 0]) > -1e-9))
        # Roots on the same cell do not couple.
        np.testing.assert_allclose(
            lsi.ham[::nk, ::nk], np.diag(diagonal[:, 0]), atol=2e-5)
        with self.assertRaisesRegex(ValueError, "CSFs"):
            mcscf.KLASSITransSymm(las_1d, nroots=3).kernel()
        for nroots in (0, 1.5, True):
            with self.assertRaisesRegex(ValueError, "nroots"):
                mcscf.KLASSITransSymm(las_1d, nroots=nroots)

    def test_unsupported(self):
        with self.assertRaisesRegex(ValueError, "trans_symm=True"):
            mcscf.KLASSITransSymm(las_1d, trans_symm=False)
        with self.assertRaisesRegex(ValueError, "charge"):
            mcscf.KLASSITransSymm(las_1d, charge=0)
        lsi = mcscf.KLASSITransSymm(las_1d)
        lsi.kernel()
        for name in ("make_rdm2", "make_rdm2s", "make_rdm12", "make_rdm12s",
                     "make_casdm2", "make_casdm2s", "make_casdm12", "make_casdm12s"):
            with self.assertRaisesRegex(NotImplementedError, "use KLASSI"):
                getattr(lsi, name)()


if __name__ == "__main__":
    unittest.main()
