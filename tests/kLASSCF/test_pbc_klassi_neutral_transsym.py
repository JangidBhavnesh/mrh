#!/usr/bin/env python

import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy import linalg

from pyscf.pbc import gto, scf

from mrh.my_pyscf.pbc import mcscf
from mrh.my_pyscf.pbc.mcscf import avas, klassi_trans, mc_ao2mo_opt
from mrh.my_pyscf.pbc.mcscf.klassi_transsym import CellPairERIs
from mrh.my_pyscf.pbc.util.transym import TranslationSymm

# Author: Bhavnesh Jangid

# Test-1: The four-cell integrals equal the matching blocks of get_h2cas for all
#         neighbor directions and distances, in 1D and 2D.
# Test-2: All matrix elements equal the full ones for the same random complex CI
#         vectors, including states that share one or both charged cells.
# Test-3: kernel gives the momentum blocks and energies of KLASSINeutralCT, with
#         core orbitals and for meshes with one or two neighbors per axis, without
#         calling the full integral code.
# Test-4: The energies also equal those of the full real-space problem.
# Test-5: A kLASSCF(trans_sym=True) reference can be used directly.
# Test-6: Unsupported input is rejected.

chain = sheet = n2 = None


def make_h2(kmesh, seed=None):
    cell = gto.Cell()
    cell.a = np.diag([2.6, 10.0 if kmesh[1] == 1 else 3.0, 10.0])
    cell.atom = "H 0 0 0; H 0.9 0.2 0"
    cell.basis = "sto-3g"
    cell.precision = 1e-8
    cell.ke_cutoff = 20
    cell.verbose = 0
    cell.build()
    kmf = scf.KRHF(cell, kpts=cell.make_kpts(kmesh, wrap_around=True)).density_fit()
    kmf.exxdiv = None
    kmf.max_cycle = 0
    kmf.kernel()
    las = mcscf.KLASCI(kmf, 2, (1, 1), kmesh=kmesh)
    mo = np.asarray(las.localize_init_guess(
        ["H 1s"], mo_coeff=np.asarray(kmf.mo_coeff)), dtype=complex)
    if seed is not None:
        # Mix orbitals differently at each k-point for larger couplings
        rng = np.random.default_rng(seed)
        for k, c in enumerate(mo):
            x = rng.standard_normal((2,) + (c.shape[1],) * 2)
            x = x[0] + 1j * x[1]
            mo[k] = c @ linalg.expm(0.2 * (x - x.conj().T))
    las.max_cycle_macro = 200
    las.kernel(mo)
    return las


def make_n2():
    """N2 with a pi active space; the cell is short along y so that py != pz."""
    cell = gto.Cell()
    cell.a = np.diag([4.0, 3.5, 10.0])
    cell.atom = "N 0 0 0; N 1.2 0 0"
    cell.basis = "sto-3g"
    cell.precision = 1e-8
    cell.ke_cutoff = 20
    cell.verbose = 0
    cell.build()
    kmesh = (3, 1, 1)
    kmf = scf.KRHF(cell, kpts=cell.make_kpts(kmesh, wrap_around=True)).density_fit()
    kmf.exxdiv = None
    kmf.kernel()
    labels = ["N 2py", "N 2pz"]
    las = mcscf.KLASCI(kmf, 4, (2, 2), kmesh=kmesh)
    las.max_cycle_macro = 200
    las.kernel(np.asarray(las.localize_init_guess(labels, mo_coeff=np.asarray(
        avas.kernel(kmf, labels, minao=cell.basis)[2])), dtype=complex))
    return las


def setUpModule():
    global chain, sheet, n2
    chain = make_h2((4, 1, 1), seed=3)
    sheet = make_h2((2, 3, 1), seed=5)
    n2 = make_n2()


def tearDownModule():
    global chain, sheet, n2
    del chain, sheet, n2


def full_tensor_blocked():
    fail = Mock(side_effect=AssertionError("full ERIs"))
    return patch.multiple(mc_ao2mo_opt, build_cas_eris=fail,
                          transform_eri_kpts_to_wannier=fail)


class KnownValues(unittest.TestCase):

    def test_ct_pair_integrals(self):
        for las in (chain, sheet):
            nk, n = las.nkpts, las.ncas
            h2 = las.get_h2cas(las.mo_coeff).reshape((nk, n) * 4).transpose(
                0, 2, 4, 6, 1, 3, 5, 7)
            ts = TranslationSymm(las.cell, las.kmesh, kpts=las.kpts)
            moved = np.array([[ts.R_to_i[ts.mod_index(f + c)] for f in ts.R_indices]
                              for c in ts.R_indices])
            # Include cell 0 itself and a cell that is not a neighbor.
            targets = [1, nk - 1, 0, 2]
            active = las.mo_coeff[:, :, las.ncore:las.ncore + n]
            direct, crossed = mc_ao2mo_opt.build_ct_pair_eris(
                las, active, CellPairERIs(las).phase, targets, moved)
            for i, j, r in np.ndindex(len(targets), len(targets), nk):
                p, q = targets[i], moved[r, targets[j]]
                np.testing.assert_allclose(direct[i, j, r], h2[p, 0, r, q],
                                           atol=1e-11, rtol=0)
                np.testing.assert_allclose(crossed[i, j, r], h2[p, q, r, 0],
                                           atol=1e-11, rtol=0)

    def random_basis(self, lsi, las, rng):
        """Neutral state and translated CT singlets with random CI vectors."""
        def random_like(ci):
            x = rng.standard_normal((2, *ci.shape))
            return (x[0] + 1j * x[1]) / np.linalg.norm(x)

        neutral = [random_like(row[0]) for row in las.ci]
        basis = [[(neutral, las.get_nelec_frs()[:, 0], 1.)]]
        lattice, orbitals = klassi_trans.prepare_orbital_translation(las, las.mo_coeff)
        shifts = [klassi_trans.orbital_translation_from_wannier(lattice, orbitals, r)
                  for r in lattice.R_indices]
        for hole, particle in lsi.pairs[::lattice.ncell]:
            state = lsi._solve_pair(hole, particle)
            state.ci = [[random_like(row[0])] for row in state.ci]
            components = lsi._singlet_components(state, hole, particle)
            basis.extend(lsi._translate_components(components, *shift) for shift in shifts)
        return basis

    def test_matrix_elements(self):
        rng = np.random.default_rng(17)
        for las in (chain, sheet, n2):
            full = mcscf.KLASSINeutralCT(las, trans_symm=True)
            lsi = mcscf.KLASSINeutralCTTransSymm(las)
            lsi._eris = CellPairERIs(las)
            basis = self.random_basis(lsi, las, rng)
            nk, size = las.nkpts, len(basis)
            expected = full._matrix_elements(basis)
            actual = lsi._matrix_elements(basis)
            pairs = [(0, 0)] + [(0, 1 + i * nk) for i in range(len(lsi.directions))]
            pairs += [(1 + i * nk, ket) for i in range(len(lsi.directions))
                      for ket in range(1, size)]
            if las is sheet:  # the full elements are slow with six cells
                pairs = pairs[::3]
            largest = 0
            for bra, ket in pairs:
                value = expected(bra, ket)
                largest = max(largest, abs(value[0])) if bra != ket else largest
                np.testing.assert_allclose(actual(bra, ket), value, atol=1e-10, rtol=0)
            # Couplings are small in N2, but far above the tolerance.
            self.assertGreater(largest, 1e-5)

    def check_same(self, actual, expected):
        self.assertTrue(actual.converged)
        np.testing.assert_allclose(actual.e_tot, expected.e_tot, atol=1e-9, rtol=0)
        for a, b in zip(actual.k_results, expected.k_results):
            self.assertEqual(a["target_k"], b["target_k"])
            np.testing.assert_allclose(a["e_tot"], b["e_tot"], atol=1e-9, rtol=0)
            # The signs of separately converged CI vectors are arbitrary.
            for name in ("ham", "ovlp"):
                np.testing.assert_allclose(abs(a[name]), abs(b[name]), atol=1e-7, rtol=0)

    def test_matches_klassi_neutral_ct(self):
        for las in (chain, sheet, n2, make_h2((2, 1, 1), seed=1)):
            with self.subTest(kmesh=las.kmesh, ncore=las.ncore):
                expected = mcscf.KLASSINeutralCT(las, trans_symm=True)
                expected.kernel()
                actual = mcscf.KLASSINeutralCTTransSymm(las)
                with full_tensor_blocked():
                    actual.kernel()
                self.check_same(actual, expected)
                self.assertTrue(all(state.eris is None for state in actual.ct_states))

    def test_matches_full_space(self):
        expected = mcscf.KLASSINeutralCT(chain)
        expected.kernel()
        actual = mcscf.KLASSINeutralCTTransSymm(chain)
        actual.kernel()
        np.testing.assert_allclose(actual.e_tot, expected.e_tot, atol=1e-8, rtol=0)
        self.assertLess(actual.e_tot[0], chain.e_tot.real - 1e-3)

    def test_translation_symmetric_klasscf_reference(self):
        guess = make_h2((3, 1, 1))
        neutral = mcscf.KLASSCF(guess._scf, 2, (1, 1), kmesh=guess.kmesh, trans_sym=True)
        with full_tensor_blocked():
            neutral.kernel(guess.mo_coeff.copy())
            self.assertTrue(neutral.converged)
            actual = mcscf.KLASSINeutralCTTransSymm(neutral)
            actual.kernel()
        old = mcscf.KLASCI(guess._scf, 2, (1, 1), kmesh=guess.kmesh)
        old.kernel(neutral.mo_coeff.copy(), ci0=neutral.ci)
        expected = mcscf.KLASSINeutralCT(old, trans_symm=True)
        expected.kernel()
        np.testing.assert_allclose(actual.e_tot, expected.e_tot, atol=1e-7, rtol=0)

    def test_unsupported(self):
        with self.assertRaisesRegex(ValueError, "trans_symm=True"):
            mcscf.KLASSINeutralCTTransSymm(chain, trans_symm=False)
        with self.assertRaisesRegex(TypeError, "neutral"):
            mcscf.KLASSINeutralCTTransSymm(object())
        las = mcscf.KLASCI(chain._scf, 2, (1, 1), kmesh=chain.kmesh)
        with self.assertRaisesRegex(ValueError, "converged"):
            mcscf.KLASSINeutralCTTransSymm(las).kernel()


if __name__ == "__main__":
    unittest.main()
