"""End-to-end charged kLASSI-PDFT tests."""

import unittest
from unittest.mock import patch

import numpy as np
from pyscf.pbc import gto, scf

from mrh.my_pyscf.pbc import mcscf, mcpdft


class KLASSIPDFTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.neutral = {}
        cell = gto.Cell()
        cell.a = np.diag([3., 10., 10.])
        cell.atom = "H 0 0 0; H .74 0 0"
        cell.basis = "sto-3g"
        cell.ke_cutoff = 20
        cell.verbose = 0
        cell.build()
        for nk in (1, 3):
            mesh = (nk, 1, 1)
            mf = scf.KRHF(cell, cell.make_kpts(mesh, wrap_around=True)).density_fit()
            mf.exxdiv = None
            mf.max_cycle = 0
            mf.kernel()
            las = mcscf.KLASCI(mf, 2, (1, 1), kmesh=mesh)
            las.kernel(las.localize_init_guess(["H 1s"], mo_coeff=np.asarray(mf.mo_coeff)))
            cls.neutral[nk] = las

    def test_gamma_agrees_with_charged_kcasci_pdft(self):
        las = self.neutral[1]
        for charge in (1, -1):
            with self.subTest(charge=charge):
                lsi = mcscf.KLASSI(las, charge=charge, trans_symm=True)
                lsi.kernel()
                pdft = mcpdft.KLASSI(lsi, "tPBE0", grids_level=0)
                with patch.object(lsi, "kernel", side_effect=AssertionError("reoptimization")):
                    e_tot, e_ot, sectors = pdft.kernel()
                cas = mcpdft.KCASCI(las._scf, "tPBE0", 2, (1, 1), charge=charge,
                                     target_k=0, grids_level=0)
                cas.kmesh = (1, 1, 1)
                cas.kernel(mo_coeff=las.mo_coeff.copy())
                np.testing.assert_allclose(e_tot, [cas.e_tot], atol=1e-8, rtol=0)
                np.testing.assert_allclose(e_ot, [cas.e_ot], atol=1e-8, rtol=0)
                np.testing.assert_allclose(pdft.e_mcwfn + e_ot, e_tot, atol=1e-12)
                np.testing.assert_allclose(sectors[0]["e_mcscf"], lsi.e_tot, atol=1e-10)

    def test_multik_symmetry_and_band_energies(self):
        las = self.neutral[3]
        results = []
        for trans_symm in (False, True):
            lsi = mcscf.KLASSI(las, charge=+1, trans_symm=trans_symm)
            lsi.kernel()
            pdft = mcpdft.kLASSIPDFT(lsi, "tPBE", grids_level=0)
            e_tot, e_ot, sectors = pdft.kernel()
            self.assertEqual([sector["target_k"] for sector in sectors], [0, 1, 2])
            np.testing.assert_allclose(pdft.energy_tot(target_k=1), (e_tot[1], e_ot[1]),
                                       atol=1e-10)
            ref = las.e_tot.real
            bands = pdft.band_energies(ref, root=0, reference_target_k=0)
            self.assertEqual([band["momentum_index"] for band in bands], [0, 2, 1])
            np.testing.assert_allclose([band["energy"] for band in bands],
                                       3 * (ref - e_tot), atol=1e-10)
            single, _, single_sectors = pdft.kernel(target_k=1)
            self.assertEqual([sector["target_k"] for sector in single_sectors], [1])
            np.testing.assert_allclose(single, e_tot[1:2], atol=1e-10)
            results.append((e_tot, e_ot))
        np.testing.assert_allclose(results[0], results[1], atol=1e-8, rtol=0)

    def test_requires_a_converged_klassi(self):
        with self.assertRaisesRegex(TypeError, "existing KLASSI"):
            mcpdft.KLASSI(self.neutral[1], "tPBE")
        lsi = mcscf.KLASSI(self.neutral[1], charge=1)
        with self.assertRaisesRegex(ValueError, "run the charged kLASSI kernel"):
            mcpdft.KLASSI(lsi, "tPBE")
