#!/usr/bin/env python

import unittest

import numpy as np

from pyscf.pbc import gto, scf

from mrh.my_pyscf.pbc.mcscf.klasscf import PBCLASSCFNoSymm, kLASSCF
from mrh.my_pyscf.pbc.mcscf.klasscf_transsym import PBCLASSCFTransSymm

# Author: Bhavnesh Jangid

# Test-1: The class validates the reference cell and starts from one root.
# Test-2: Several roots, a charged cell, and unequal cells are rejected.
# Test-3: Unfinished methods raise instead of using full-tensor parent code.
# Test-4: kLASSCF selects the class from trans_sym.

kmf = None
kmesh = (2, 1, 1)


def setUpModule():
    global kmf
    cell = gto.Cell()
    cell.a = np.diag([3.0, 10.0, 10.0])
    cell.atom = "H 0 0 0; H 0.74 0 0"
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


def tearDownModule():
    global kmf
    del kmf


def make_las(**kwargs):
    return PBCLASSCFTransSymm(kmf, 2, (1, 1), kmesh=kmesh, **kwargs)


class KnownValues(unittest.TestCase):

    def test_reference_cell(self):
        las = make_las(ref_cell=1)
        self.assertIsInstance(las, PBCLASSCFNoSymm)
        self.assertTrue(las.trans_sym)
        self.assertEqual(las.ref_cell, 1)
        with self.assertRaisesRegex(ValueError, "ref_cell"):
            make_las(ref_cell=2)

    def test_rejects_unsupported_states(self):
        las = make_las()
        with self.assertRaisesRegex(NotImplementedError, "one root"):
            las.state_average_([0.5, 0.5])
        las.weights = [0.5, 0.5]
        with self.assertRaisesRegex(NotImplementedError, "one root"):
            las.check_trans_symm()

        las = make_las()
        las.charge = 1
        with self.assertRaisesRegex(ValueError, "charged cell"):
            las.check_trans_symm()

        las = make_las()
        las.nelecas_sub[1] = (2, 0)
        with self.assertRaisesRegex(ValueError, "active-electron"):
            las.check_trans_symm()

        las = make_las()
        las.fciboxes[1].fcisolvers[0].smult = 3
        with self.assertRaisesRegex(ValueError, "spin multiplicity"):
            las.check_trans_symm()

    def test_unfinished_methods_raise(self):
        las = make_las()
        for name in ("kernel", "fixed_ci_energy", "get_h2cas", "h1e_for_las",
                     "make_casdm2", "get_ugg", "get_grad", "get_hop"):
            with self.subTest(name), self.assertRaisesRegex(NotImplementedError, name):
                getattr(las, name)()

    def test_factory(self):
        las = kLASSCF(kmf, 2, (1, 1), kmesh=kmesh, trans_sym=True, ref_cell=1)
        self.assertIs(type(las), PBCLASSCFTransSymm)
        self.assertEqual(las.ref_cell, 1)
        with self.assertRaisesRegex(ValueError, "ref_cell"):
            kLASSCF(kmf, 2, (1, 1), kmesh=kmesh, trans_sym=True, ref_cell=2)

        old = kLASSCF(kmf, 2, (1, 1), kmesh=kmesh)
        self.assertIs(type(old), PBCLASSCFNoSymm)
        self.assertIsNone(old.ref_cell)


if __name__ == "__main__":
    unittest.main()
