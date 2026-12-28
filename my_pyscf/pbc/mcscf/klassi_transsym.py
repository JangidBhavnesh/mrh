"""Charged k-LASSI without the full active-space two-electron integrals.

KLASSI builds the Wannier integrals of the whole supercell, (nk*ncas)**4
numbers. KLASSITransSymm gives the same H, S, energies and momentum blocks from
2 * nk**2 * ncas**4 numbers. For ncas = 10 the two-electron integrals take

    k-mesh      KLASSI      KLASSITransSymm
    2x2x2       0.7 GB      0.02 GB
    3x3x3        85 GB      0.23 GB
    4x4x4       2.7 TB       1.3 GB

Why this is possible
    H conserves charge, and in <charge on cell c|H|charge on cell a> only c and
    a change their electron count. Every other cell f must keep its electrons,
    so the only integrals are (c a|f f) and (c f|f a), and their electron
    exchanges. The case c = a gives the diagonal elements, and also the mean
    field and the energy of the charged k-LASCI state. This is exact: no
    integral is screened or neglected.

What is supported
    * One added electron or one hole (charge -1 or +1), one root per cell.
    * Neutral references from kLASCI or kLASSCF, also kLASSCF(trans_sym=True).
    * kernel, kernel_kpts, spin_square, the translation checks, and the active
      1-RDMs (make_rdm1, make_rdm1s).

What is not supported
    * make_rdm2, make_rdm2s, make_rdm12, make_rdm12s, and therefore
      kLASSI-PDFT: the active 2-RDM is itself an (nk*ncas)**4 array. These raise
      NotImplementedError; use KLASSI. An on-top density built cell by cell
      would be needed instead.
    * Neutral charge-transfer states (KLASSINeutralCT). Moving an electron
      changes two cells in the bra and two in the ket, so up to four cells
      differ and the two integral types above are not enough.
    * Several local roots or several charged spin channels per cell.
    * Shifted or incomplete k-meshes, and active orbitals that translate with
      more than a scalar phase. These are rejected.
"""

import numpy as np

from pyscf import lib
from pyscf.pbc.lib import kpts_helper

from mrh.my_pyscf.pbc.mcscf.klasci import PBCLASCIChargedTransSymm
from mrh.my_pyscf.pbc.mcscf.mc_ao2mo_opt import build_cell_pair_eris
from mrh.my_pyscf.pbc.mcscf.productstate import ImpureProductStateFCISolver
from mrh.my_pyscf.pbc.util.transym import TranslationSymm
from mrh.my_pyscf.pbc.util.wannier import get_wannier_orbs

# Author: Bhavnesh Jangid


def _not_implemented(name, reason):
    """Block an inherited method that needs a full active-space tensor."""
    def method(self, *args, **kwargs):
        raise NotImplementedError(f"{name} is not implemented in {type(self).__name__}: {reason}")
    method.__name__ = name
    return method


class CellPairERIs:
    """Wannier active-space ERIs (c a|f f) and (c f|f a) for cells c, a, f.

    It takes the place of the full array from get_h2cas in the product-state
    solver, which reads only the one-cell block: eris[i:j,i:j,i:j,i:j]. Any
    other slice raises an error.

    Attributes:
        h2frag : (n, n, n, n) one-cell integrals, equal for all cells
        relative : (nk, nk) integers, cell of R_f - R_g for cells g and f
        mo_cas : active orbitals used for the integrals
    """

    def __init__(self, las, mo_coeff=None):
        if mo_coeff is None:
            mo_coeff = las.mo_coeff
        active = slice(las.ncore, las.ncore + las.ncas)
        self.mo_cas = np.array(np.asarray(mo_coeff)[:, :, active], dtype=complex)
        nkpts, _, ncas = self.mo_cas.shape
        self.nkpts, self.ncas = nkpts, ncas
        log = lib.logger.new_logger(las)
        log.info('k-LASSI two-cell integrals: %.0f MB (full active space: %.0f MB)',
                 32e-6 * nkpts**2 * ncas**4, 16e-6 * (nkpts * ncas)**4)

        # Bloch and Wannier orbitals differ only by a phase per k-point and cell.
        phase = get_wannier_orbs(las._scf, las.kmesh, self.mo_cas)[-1]
        phase = phase.reshape(nkpts, ncas, nkpts, ncas)
        self._phase = np.einsum('kafa->kf', phase) / ncas
        expected = np.einsum('kf,ab->kafb', self._phase, np.eye(ncas))
        if np.max(abs(phase - expected)) > 1e-8:
            raise ValueError('Active orbitals must be orthonormal at every k-point')

        kconserv = kpts_helper.get_kconserv(las._scf.cell, las._scf.kpts)
        self._ppaa, self._paap = build_cell_pair_eris(las, self.mo_cas, kconserv)
        # (k1, k2) and k3 = 0 fix the last momentum. The phase of cell f depends
        # only on the momentum transfer, so k3 = 0 represents every k3.
        self._phase_f = self._phase[0].conj() * self._phase[kconserv[:, :, 0]]

        ts = TranslationSymm(las.cell, las.kmesh, kpts=las.kpts)
        self.relative = np.array([
            [ts.R_to_i[ts.mod_index(f - g)] for f in ts.R_indices]
            for g in ts.R_indices])
        self._coulomb0 = self._to_cells(self._ppaa, 0, 0)
        self._exchange0 = self._to_cells(self._paap, 0, 0)
        self.h2frag = self._coulomb0[0]

    def _to_cells(self, eri, c, a):
        nkpts, ncas = self.nkpts, self.ncas
        weights = np.multiply.outer(self._phase[:, c].conj(), self._phase[:, a])
        weights = (weights[:, :, None] * self._phase_f).reshape(nkpts**2, nkpts)
        blocks = weights.T @ eri.reshape(nkpts**2, ncas**4)
        return blocks.reshape((nkpts,) + (ncas,) * 4)

    def coulomb(self, c, a):
        """Return (c a|f f) with shape (nk, n, n, n, n), first axis f."""
        if c == a:
            return self._coulomb0[self.relative[c]]
        return self._to_cells(self._ppaa, c, a)

    def exchange(self, c, a):
        """Return (c f|f a) with shape (nk, n, n, n, n), first axis f."""
        if c == a:
            return self._exchange0[self.relative[c]]
        return self._to_cells(self._paap, c, a)

    def __getitem__(self, slices):
        start = getattr(slices[0], 'start', None) if isinstance(slices, tuple) else None
        if (start is None or start % self.ncas or len(slices) != 4
                or not 0 <= start < self.nkpts * self.ncas
                or any(s != slice(start, start + self.ncas) for s in slices)):
            raise NotImplementedError(
                'CellPairERIs only gives the four-index block of one cell')
        return self.h2frag


def cell_potential(casdm1s, eris):
    """Mean field on every cell from the electrons of all other cells.

        v[g,s] = sum_(f != g) [ (g g|f f) D_f - (g f|f g) D_f,s ]

    casdm1s has shape (nk, 2, n, n) and holds <p^+ q>. Returns the same shape.
    """
    casdm1s = np.asarray(casdm1s)
    casdm1 = casdm1s.sum(axis=1)
    potential = np.empty(casdm1s.shape, dtype=complex)
    for g in range(eris.nkpts):
        others = np.arange(eris.nkpts) != g
        coulomb = np.einsum('fpqrs,frs->pq', eris.coulomb(g, g)[others], casdm1[others])
        exchange = np.einsum('fpsrq,fxrs->xpq', eris.exchange(g, g)[others], casdm1s[others])
        potential[g] = coulomb - exchange
    return potential


class CellPairProductStateFCISolver(ImpureProductStateFCISolver):
    """Product-state CI solver that takes CellPairERIs as h2.

    The CI iterations, guesses and gradients of the parent class only read the
    one-cell integrals. Only the mean field and the energy are replaced: they
    are summed over pairs of cells instead of contracting a full 2-RDM.
    """

    def _cell_terms(self, h1, eris, ci, norb_f, nelec_f):
        """Return h1 blocks, 1-RDMs, mean fields, and one-cell energies."""
        nkpts, ncas = eris.nkpts, eris.ncas
        cells = np.arange(nkpts)
        dm1s = np.stack(self.make_rdm1s(ci, norb_f, nelec_f))
        dm1s = dm1s.reshape(2, nkpts, ncas, nkpts, ncas)[:, cells, :, cells]
        if h1.ndim < 3:
            h1 = np.stack([h1, h1])
        h1 = h1.reshape(2, nkpts, ncas, nkpts, ncas)[:, cells, :, cells]
        energies = np.einsum('fspq,fspq->f', h1, dm1s).astype(complex)
        for f, (c, solver) in enumerate(zip(ci, self.fcisolvers)):
            dm2 = solver.make_rdm2(c, norb_f[f], self._get_nelec(solver, nelec_f[f]))
            energies[f] += .5 * np.einsum('pqrs,pqrs->', eris.h2frag, np.asarray(dm2))
        return h1, dm1s, cell_potential(dm1s, eris), energies

    def energy_elec(self, h1, h2, ci, norb_f, nelec_f, ecore=0, **kwargs):
        _, dm1s, potential, energies = self._cell_terms(h1, h2, ci, norb_f, nelec_f)
        return ecore + energies.sum() + .5 * np.einsum('fspq,fspq->', potential, dm1s)

    def project_hfrag(self, h1, h2, ci, norb_f, nelec_f, ecore=0, **kwargs):
        h1, dm1s, potential, energies = self._cell_terms(h1, h2, ci, norb_f, nelec_f)
        coupling = np.einsum('fspq,fspq->f', potential, dm1s)
        total = ecore + energies.sum() + .5 * coupling.sum()
        # The CI energy of cell f plus h0eff[f] is the total energy.
        return list(h1 + potential), list(total - energies - coupling), ci

    make_rdm2 = _not_implemented('make_rdm2', 'it is a full active-space 2-RDM')


class PBCLASCIChargedCellPair(PBCLASCIChargedTransSymm):
    """Charged k-LASCI from CellPairERIs instead of the full integrals.

    The CI vectors of all cells are optimized, as in the parent class: the
    charge breaks translation symmetry, so the neutral cells relax differently.
    get_h2cas returns a CellPairERIs object. eris can be set beforehand to share
    one object between calculations with the same active orbitals.
    """

    _product_solver_cls = CellPairProductStateFCISolver
    eris = None

    def get_h2cas(self, mo_coeff=None):
        if mo_coeff is None:
            mo_coeff = self.mo_coeff
        active = np.asarray(mo_coeff)[:, :, self.ncore:self.ncore + self.ncas]
        if self.eris is None or not np.array_equal(self.eris.mo_cas, active):
            self.eris = CellPairERIs(self, mo_coeff)
            self._keys.add('eris')
        return self.eris

    h2e_for_cas = get_h2cas

    def h1e_for_las(self, mo_coeff=None, ci=None, eri_cas=None, casdm1frs=None):
        """One-electron Hamiltonian of every cell in the field of the others.

        Returns one (1, 2, n, n) array per cell. It is used for the CI guess.
        """
        if mo_coeff is None:
            mo_coeff = self.mo_coeff
        if eri_cas is None:
            eri_cas = self.get_h2cas(mo_coeff)
        if casdm1frs is None:
            casdm1frs = self.states_make_casdm1s_sub(ci=ci)
        h1eff = self.h1e_for_cas(mo_coeff=mo_coeff)[0]
        n = self.ncas
        potential = cell_potential([dm[0] for dm in casdm1frs], eri_cas)
        return [(h1eff[f*n:f*n+n, f*n:f*n+n] + v)[None] for f, v in enumerate(potential)]

    get_h1eff = get_h1las = h1e_for_las

    def _check_translation_symmetry(self, mo_coeff, h1e, h2e):
        # CellPairERIs are translation symmetric by construction.
        super()._check_translation_symmetry(mo_coeff, h1e, None)


for _name in ('get_h2eff', 'ao2mo', '_get_h2eff_df', 'get_h2eff_slice',
              'energy_elec', 'states_energy_elec', 'states_make_casdm2',
              'state_make_casdm2', 'make_casdm2', 'make_casdm2s',
              'make_casdm3', 'make_casdm3s', 'lassi'):
    setattr(PBCLASCIChargedCellPair, _name,
            _not_implemented(_name, 'it needs full active-space tensors'))
del _name
