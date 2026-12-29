#!/usr/bin/env python

import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy import linalg

from pyscf.pbc import gto, scf

from pyscf import lib

from mrh.my_pyscf.pbc import mcpdft, mcscf
from mrh.my_pyscf.pbc.mcpdft import klaspdft_transsym, klassipdft_transsym
from mrh.my_pyscf.pbc.mcpdft.klassipdft_transsym import (
    MomentumStates, kLASSIPDFTTransSymm,
)
from mrh.my_pyscf.pbc.mcscf import avas, mc_ao2mo_opt
from mrh.my_pyscf.pbc.util.wannier import get_wannier_orbs

# Author: Bhavnesh Jangid

# Test-1: The active 1-RDMs and on-top pair densities at random points equal those
#         from the full RDMs, for all momenta of holes and electrons.
# Test-2: LDA, GGA and hybrid PDFT energies equal kLASSIPDFT for all momenta, in 1D
#         and 2D, with core orbitals and for a high-spin charged cell. The full
#         integrals and 2-RDMs are never built.
# Test-3: Single momenta and band energies follow the kLASSIPDFT conventions.
# Test-4: A kLASSCF(trans_sym=True) reference can be used directly.
# Test-5: Wrong inputs, fully translated functionals, and different exchange and
#         correlation hybrid fractions raise clear errors.
# Test-6: Tests 1 and 2 also hold for several local roots per cell.
# Test-7: Real products of orbital pairs give the complex result.
# Test-8: On-top energies do not depend on the number of threads or the grid blocks.

chain = sheet = n2 = None


def make_h2(kmesh, seed=None):
    cell = gto.Cell()
    cell.a = np.diag([3.0, 10.0 if kmesh[1] == 1 else 3.4, 10.0])
    cell.atom = "H 0 0 0; H 0.7 0.2 0"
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
    las.mo_coeff = np.asarray(las.localize_init_guess(
        ["H 1s"], mo_coeff=np.asarray(kmf.mo_coeff)), dtype=complex)
    if seed is not None:
        # Complex orbitals without inversion symmetry between k and -k
        rng = np.random.default_rng(seed)
        for k, c in enumerate(las.mo_coeff):
            x = rng.standard_normal((2,) + (c.shape[1],) * 2)
            x = x[0] + 1j * x[1]
            las.mo_coeff[k] = c @ linalg.expm(0.2 * (x - x.conj().T))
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
    las.mo_coeff = np.asarray(las.localize_init_guess(labels, mo_coeff=np.asarray(
        avas.kernel(kmf, labels, minao=cell.basis)[2])), dtype=complex)
    las.max_cycle_macro = 200
    return las


def setUpModule():
    global chain, sheet, n2
    chain = make_h2((4, 1, 1), seed=3)
    sheet = make_h2((2, 3, 1))
    n2 = make_n2()


def tearDownModule():
    global chain, sheet, n2
    del chain, sheet, n2


def full_tensors_blocked():
    fail = Mock(side_effect=AssertionError("full active-space tensor"))
    return patch.multiple(mc_ao2mo_opt, build_cas_eris=fail,
                          transform_eri_kpts_to_wannier=fail)


def run_pair(las, functional="tPBE", **options):
    """Run kLASSI-PDFT with the full 2-RDM and with the cell transitions."""
    results = []
    for cls in (mcscf.KLASSI, mcscf.KLASSITransSymm):
        lsi = cls(las, trans_symm=True, **options)
        lsi.kernel()
        results.append(mcpdft.KLASSI(lsi, functional, grids_level=0))
    results[0].kernel()
    with full_tensors_blocked():
        results[1].kernel()
    return results


class KnownValues(unittest.TestCase):

    def check_energies(self, expected, actual):
        self.assertIsInstance(actual, kLASSIPDFTTransSymm)
        self.assertNotIsInstance(expected, kLASSIPDFTTransSymm)
        for name in ("e_tot", "e_ot", "e_mcwfn", "e_mcscf"):
            np.testing.assert_allclose(getattr(actual, name), getattr(expected, name),
                                       atol=1e-9, rtol=0, err_msg=name)

    def test_densities(self):
        self.check_densities(((chain, 1), (sheet, -1), (n2, 1), (n2, -1)))

    def test_densities_roots_h2(self):
        self.check_densities(((chain, 1), (sheet, -1)), nroots=2)

    def test_densities_roots_n2(self):
        self.check_densities(((n2, 1),), nroots=3)

    def check_densities(self, systems, nroots=1):
        for las, charge in systems:
            nk, n = las.nkpts, las.ncas
            full = mcscf.KLASSI(las, charge=charge, trans_symm=True, nroots=nroots)
            lsi = mcscf.KLASSITransSymm(las, charge=charge, nroots=nroots)
            full.kernel()
            lsi.kernel()
            # Use the same phases of the local roots in both calculations.
            lsi.ci = full.ci
            lsi.ham, lsi.ovlp = full.ham, full.ovlp
            blocks = lsi.kernel_kpts()
            si = np.concatenate([block["si"] for block in blocks], axis=1)
            states = MomentumStates(lsi, si)
            active = las.mo_coeff[:, :, las.ncore:las.ncore + n]
            phase = get_wannier_orbs(las._scf, las.kmesh, active)[-1]
            points = np.random.default_rng(1).random((20, 3)) * .3 @ las.cell.lattice_vectors()
            ao = las.cell.pbc_eval_gto("GTOval", points, kpts=las.kpts)
            orbitals = sum(ao[k] @ active[k] @ phase[k] for k in range(nk)) / np.sqrt(nk)
            casdm1s = states.make_casdm1s_kpts()
            density = states.ontop_density(orbitals.reshape(-1, nk, n))
            for state in range(nk * nroots):
                dm1s = full.make_rdm1s(state, si=si)
                expected = np.einsum("kap,spq,kbq->skab", phase, dm1s, phase.conj())
                np.testing.assert_allclose(casdm1s[state], expected, atol=1e-9, rtol=0)
                dm2 = full.make_rdm2(state, si=si)
                expected = .5 * np.einsum("gp,gq,gr,gs,pqrs->g", orbitals.conj(), orbitals,
                                          orbitals.conj(), orbitals, dm2, optimize=True)
                self.assertGreater(abs(expected).max(), 1e-6)
                np.testing.assert_allclose(density[state], expected, rtol=1e-8,
                                           atol=1e-9 * abs(expected).max())

    def test_energies(self):
        for las, functional, options in (
                (chain, "tPBE", dict(charge=-1)), (chain, "tLDA,VWN3", dict(charge=1)),
                (sheet, "tPBE0", dict(charge=1)), (n2, "tPBE", dict(charge=1)),
                (n2, "tPBE0", dict(charge=-1)),
                (n2, "tPBE0", dict(charge=1, charged_spin=3))):
            with self.subTest(functional=functional, kmesh=las.kmesh, **options):
                expected, actual = run_pair(las, functional, **options)
                self.check_energies(expected, actual)
                self.assertEqual(len(actual.e_tot), las.nkpts)

    def check_roots(self, las, functional, nroots, **options):
        expected, actual = run_pair(las, functional, nroots=nroots, **options)
        self.check_energies(expected, actual)
        self.assertEqual(len(actual.e_tot), nroots * las.nkpts)

    def test_energies_roots_chain(self):
        self.check_roots(chain, "tPBE", 2, charge=-1)

    def test_energies_roots_sheet(self):
        self.check_roots(sheet, "tPBE0", 2, charge=1)

    def test_energies_roots_n2(self):
        self.check_roots(n2, "tPBE0", 3, charge=1)

    def test_real_orbital_pairs(self):
        rng = np.random.default_rng(9)
        n = 4
        orbitals, tensor, local = (
            rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
            for shape in ((6, 3, n), (n * n, 5), (n * n, n * n)))
        expected = np.einsum("gfp,gfq->gfpq", orbitals.conj(), orbitals).reshape(6, 3, -1)
        pairs = klassipdft_transsym._pair_products(orbitals)
        self.assertEqual(pairs.dtype, float)
        np.testing.assert_allclose(
            klassipdft_transsym._real_product(pairs, klassipdft_transsym._real_pairs(tensor)),
            expected @ tensor, atol=1e-12, rtol=0)
        local_real = klassipdft_transsym._real_pairs(klassipdft_transsym._real_pairs(local).T)
        np.testing.assert_allclose(
            np.einsum("gfp,pq,gfq->gf", pairs, local_real, pairs),
            np.einsum("gfp,pq,gfq->gf", expected, local, expected), atol=1e-11, rtol=0)

    def test_threads_and_grid_blocks(self):
        lsi = mcscf.KLASSITransSymm(chain, charge=1, nroots=2)
        lsi.kernel()
        energies = []
        for nthreads, block in ((1, 10**6), (1, 100), (4, 37)):
            with lib.with_omp_threads(nthreads), \
                    patch.object(klaspdft_transsym, "GRID_BLOCK", block):
                energies.append(mcpdft.KLASSI(lsi, "tPBE", grids_level=0).kernel()[1])
        for energy in energies[1:]:
            np.testing.assert_allclose(energy, energies[0], atol=1e-11, rtol=0)

    def test_momentum_selection(self):
        expected, actual = run_pair(chain, charge=1)
        energies = actual.e_tot.copy(), actual.e_ot.copy()
        reference = float(expected.e_mcscf.mean())
        for a, b in zip(actual.band_energies(reference, root=0),
                        expected.band_energies(reference, root=0)):
            self.assertAlmostEqual(a["energy"], b["energy"], 8)
        np.testing.assert_allclose(actual.energy_tot(target_k=1),
                                   (energies[0][1], energies[1][1]), atol=1e-10)
        single, _, sectors = actual.kernel(target_k=2)
        self.assertEqual([sector["target_k"] for sector in sectors], [2])
        np.testing.assert_allclose(single, energies[0][2:3], atol=1e-10)

    def test_translation_symmetric_klasscf_reference(self):
        neutral = mcscf.KLASSCF(sheet._scf, 2, (1, 1), kmesh=sheet.kmesh, trans_sym=True)
        with full_tensors_blocked():
            neutral.kernel(sheet.mo_coeff.copy())
            self.assertTrue(neutral.converged)
            lsi = mcscf.KLASSITransSymm(neutral, charge=1)
            lsi.kernel()
            actual = mcpdft.KLASSI(lsi, "tPBE0", grids_level=0)
            actual.kernel()
        old = mcscf.KLASCI(sheet._scf, 2, (1, 1), kmesh=sheet.kmesh)
        old.mo_coeff = neutral.mo_coeff.copy()
        lsi = mcscf.KLASSI(old, charge=1, trans_symm=True)
        lsi.kernel()
        expected = mcpdft.KLASSI(lsi, "tPBE0", grids_level=0)
        expected.kernel()
        self.check_energies(expected, actual)

    def test_errors(self):
        lsi = mcscf.KLASSITransSymm(chain, charge=1)
        with self.assertRaisesRegex(ValueError, "run the charged kLASSI kernel"):
            mcpdft.KLASSI(lsi, "tPBE")
        lsi.kernel()
        with self.assertRaisesRegex(NotImplementedError, "gradient"):
            mcpdft.KLASSI(lsi, "ftPBE", grids_level=0).kernel()
        pdft = mcpdft.KLASSI(lsi, "tPBE", grids_level=0)
        with patch.object(pdft.otfnal._numint, "rsh_and_hybrid_coeff",
                          return_value=(0, 0, (.3, .1))):
            with self.assertRaisesRegex(NotImplementedError, "equal"):
                pdft.kernel()
        full = mcscf.KLASSI(chain, charge=1)
        with self.assertRaisesRegex(TypeError, "KLASSITransSymm"):
            kLASSIPDFTTransSymm(full, "tPBE")


if __name__ == "__main__":
    unittest.main()
