#!/usr/bin/env python

import unittest
from types import SimpleNamespace

import numpy as np
from scipy import linalg

from pyscf import lib
from pyscf.pbc import gto, scf
from pyscf.pbc.lib import kpts_helper

from mrh.my_pyscf.pbc.mcscf.klasscf import (
    PBCLASSCFNoSymm, _fixed_ci_energies, kLASSCF,
)
from mrh.my_pyscf.pbc.mcscf.klasscf_transsym import PBCLASSCFTransSymm
from mrh.my_pyscf.pbc.mcscf.mc_ao2mo_opt import build_fragment_eris

# Author: Bhavnesh Jangid

# Test-1: The class validates the reference cell and starts from one root.
# Test-2: Several roots, a charged cell, and unequal cells are rejected.
# Test-3: Unfinished methods raise instead of using full-tensor parent code.
# Test-4: kLASSCF selects the class from trans_sym.
# Test-5: The one-cell integrals equal every diagonal cell block of get_h2cas.
# Test-6: The fixed-CI energy equals the full-tensor energy, for complex
#         orbitals and CI, with and without core orbitals. exxdiv is rejected.
# Test-7: CI vectors may differ between cells only by a phase.
# Test-8: The packed variables span the same rotations as the full class, and
#         give the same dot products when all cells have equal CI.
# Test-9: The CI gradient equals the full-tensor gradient in every cell.
# Test-10: The orbital gradient and packed gradient equal the full-tensor ones,
#          with and without core orbitals.

kmf = None
kmesh = (3, 1, 1)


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


def random_mos(mf, seed=1):
    """Mix all orbitals by a different complex unitary at each k-point."""
    rng = np.random.default_rng(seed)
    mos = []
    for c in mf.mo_coeff:
        x = rng.standard_normal((2, c.shape[1], c.shape[1]))
        x = x[0] + 1j * x[1]
        mos.append(c @ linalg.expm(0.3 * (x - x.conj().T)))
    return np.asarray(mos)


def random_ci(ncas, rng):
    """Same random complex CI vector for all cells: (1a,1b) singlet or (1a,0b)."""
    if ncas == 2:
        x = rng.standard_normal((2, 2, 2))
        c = x[0] + 1j * x[1]
        c = c + c.T
    else:
        c = np.ones((1, 1), dtype=complex)
    c /= np.linalg.norm(c)
    return [[c.copy()] for _ in range(np.prod(kmesh))]


class KnownValues(unittest.TestCase):

    def test_reference_cell(self):
        las = make_las(ref_cell=1)
        self.assertIsInstance(las, PBCLASSCFNoSymm)
        self.assertTrue(las.trans_sym)
        self.assertEqual(las.ref_cell, 1)
        with self.assertRaisesRegex(ValueError, "ref_cell"):
            make_las(ref_cell=3)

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
        for name in ("kernel", "get_h2cas", "h1e_for_las",
                     "make_casdm2", "get_hop"):
            with self.subTest(name), self.assertRaisesRegex(NotImplementedError, name):
                getattr(las, name)()

    def test_factory(self):
        las = kLASSCF(kmf, 2, (1, 1), kmesh=kmesh, trans_sym=True, ref_cell=1)
        self.assertIs(type(las), PBCLASSCFTransSymm)
        self.assertEqual(las.ref_cell, 1)
        with self.assertRaisesRegex(ValueError, "ref_cell"):
            kLASSCF(kmf, 2, (1, 1), kmesh=kmesh, trans_sym=True, ref_cell=3)

        old = kLASSCF(kmf, 2, (1, 1), kmesh=kmesh)
        self.assertIs(type(old), PBCLASSCFNoSymm)
        self.assertIsNone(old.ref_cell)

    def test_fragment_integrals(self):
        mo = random_mos(kmf)
        old = kLASSCF(kmf, 2, (1, 1), kmesh=kmesh)
        full = old.get_h2cas(mo)
        for cell in range(3):
            h2 = make_las(ref_cell=cell).get_h2frag(mo)
            s = slice(2 * cell, 2 * cell + 2)
            np.testing.assert_allclose(h2, full[s, s, s, s], atol=1e-11)

    def test_fragment_integrals_negative_factors(self):
        """Low-dimensional DF has rows with negative sign; use a model of it."""
        cell, kpts, nao, naux = kmf.cell, kmf.kpts, 2, 5
        rng = np.random.default_rng(2)
        x = rng.standard_normal((2, 3, 3, naux, nao, nao))
        factors = x[0] + 1j * x[1]

        class ModelDF:
            _cderi = True
            blockdim = 240

            def sr_loop(self, pair, *args):
                i, j = (int(np.argmin(np.linalg.norm(kpts - k, axis=1))) for k in pair)
                block = factors[i, j].reshape(naux, -1)
                yield block[:3].real, block[:3].imag, 1
                yield block[3:].real, block[3:].imag, -1

        df = ModelDF()
        df.cell = cell
        mc = SimpleNamespace(_scf=SimpleNamespace(with_df=df, kpts=kpts),
                             max_memory=4000)
        mo = np.asarray([np.eye(nao)] * 3, dtype=complex)
        sign = np.array([1, 1, 1, -1, -1])
        kconserv = kpts_helper.get_kconserv(cell, kpts)
        ref = sum(np.einsum("Lpq,Lrs,L->pqrs", factors[a, b],
                            factors[c, kconserv[a, b, c]], sign)
                  for a, b, c in np.ndindex(3, 3, 3)) / 27
        np.testing.assert_allclose(build_fragment_eris(mc, mo), ref, atol=1e-12)

    def test_fixed_ci_energy(self):
        rng = np.random.default_rng(3)
        mo = random_mos(kmf)
        # The first case is (1a,1b) in 2 orbitals; the second has one core
        # orbital and an open-shell (1a,0b) active electron.
        for ncas, nelecas, ncore in ((2, (1, 1), 0), (1, (1, 0), 1)):
            with self.subTest(ncore=ncore):
                args = (kmf, ncas, nelecas)
                kwargs = dict(kmesh=kmesh, ncore=ncore)
                old = kLASSCF(*args, **kwargs)
                new = kLASSCF(*args, trans_sym=True, ref_cell=1, **kwargs)
                ci = random_ci(ncas, rng)
                ref = _fixed_ci_energies(old, mo, ci, old.get_h2cas(mo))[0]
                self.assertAlmostEqual(new.fixed_ci_energy(mo, ci), ref.real, 9)

    def test_exxdiv_is_rejected(self):
        las = make_las()
        with lib.temporary_env(kmf, exxdiv="ewald"):
            with self.assertRaisesRegex(NotImplementedError, "exxdiv"):
                make_las()
            with self.assertRaisesRegex(NotImplementedError, "exxdiv"):
                las.fixed_ci_energy(random_mos(kmf), random_ci(2, np.random.default_rng(1)))

    def test_reference_ci(self):
        las = make_las(ref_cell=1)
        c = np.array([[0.8, 0.0], [0.0, 0.6]], dtype=complex)
        ci = [[c * np.exp(1j * angle)] for angle in (0.3, 0.0, 1.0)]
        np.testing.assert_array_equal(las.get_ref_ci(ci), c)
        ci[2] = [np.array([[0.8, 0.0], [0.0, -0.6]], dtype=complex)]
        with self.assertRaisesRegex(ValueError, "cell 2 differs"):
            las.get_ref_ci(ci)

    def test_variables(self):
        rng = np.random.default_rng(4)
        mo = random_mos(kmf)
        for ncas, nelecas, ncore in ((2, (1, 1), 0), (1, (1, 0), 1)):
            with self.subTest(ncore=ncore):
                ci = random_ci(ncas, rng)
                args, kwargs = (kmf, ncas, nelecas), dict(kmesh=kmesh, ncore=ncore)
                old = kLASSCF(*args, **kwargs).get_ugg(mo_coeff=mo, ci=ci)
                new = kLASSCF(*args, trans_sym=True, ref_cell=1, **kwargs).get_ugg(
                    mo_coeff=mo, ci=ci)
                self.assertEqual(new.nvar_orb, old.nvar_orb)
                self.assertEqual(3 * new.nvar_ci, old.nvar_ci)

                x = rng.standard_normal((2, 2, 3, 2, 2))
                k1, k2 = x[:, 0] + 1j * x[:, 1]
                k1, k2 = (k - k.conj().transpose(0, 2, 1) for k in (k1, k2))
                np.testing.assert_allclose(
                    new.unpack_orb(new.pack_orb(k1)), old.unpack_orb(old.pack_orb(k1)),
                    atol=1e-12)

                c1, c2 = random_ci(ncas, rng), random_ci(ncas, rng)
                self.assertAlmostEqual(
                    np.vdot(new.pack(k1, c1), new.pack(k2, c2)).real,
                    np.vdot(old.pack(k1, c1), old.pack(k2, c2)).real, 11)

                y = new.pack(k1, c1)
                np.testing.assert_allclose(new.pack(*new.unpack(y)), y, atol=1e-12)
                np.testing.assert_allclose(new.unpack(y)[1][2][0], c1[2][0], atol=1e-12)

    def test_ci_gradient(self):
        rng = np.random.default_rng(5)
        mo, ci = random_mos(kmf), random_ci(2, rng)
        ref = kLASSCF(kmf, 2, (1, 1), kmesh=kmesh).get_grad_ci(mo_coeff=mo, ci=ci)
        grad = make_las(ref_cell=1).get_grad_ci(mo_coeff=mo, ci=ci)
        self.assertGreater(np.linalg.norm(ref[0][0]), 1e-2)
        for (g,), (r,) in zip(grad, ref):
            np.testing.assert_allclose(g, r, atol=1e-10)

    def test_gradient(self):
        rng = np.random.default_rng(6)
        mo = random_mos(kmf)
        for ncas, nelecas, ncore in ((2, (1, 1), 0), (1, (1, 0), 1)):
            args, kwargs = (kmf, ncas, nelecas), dict(kmesh=kmesh, ncore=ncore)
            old = kLASSCF(*args, **kwargs)
            new = kLASSCF(*args, trans_sym=True, ref_cell=1, **kwargs)
            ci = random_ci(ncas, rng)
            for hermi in (-1, 0, 1):
                with self.subTest(ncore=ncore, hermi=hermi):
                    ref = old.get_grad_orb(mo_coeff=mo, ci=ci, hermi=hermi)
                    self.assertGreater(np.linalg.norm(ref), 1e-2)
                    np.testing.assert_allclose(
                        new.get_grad_orb(mo, ci, hermi=hermi), ref, atol=1e-9)
            with self.subTest(ncore=ncore, packed=True):
                g_old = old.get_grad(mo_coeff=mo, ci=ci)
                g_new = new.get_grad(mo_coeff=mo, ci=ci)
                self.assertAlmostEqual(
                    np.linalg.norm(g_new), np.linalg.norm(g_old), 9)


if __name__ == "__main__":
    unittest.main()
