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
    * One added electron or one hole (charge -1 or +1).
    * Several CI roots of the charged cell (nroots), with all other cells frozen.
    * Neutral references from kLASCI or kLASSCF, also kLASSCF(trans_sym=True).
    * kernel, kernel_kpts, spin_square, the translation checks, and the active
      1-RDMs (make_rdm1, make_rdm1s).
    * kLASSI-PDFT with translated functionals, for example tPBE and tPBE0. It
      uses CellTransition instead of the 2-RDM; see mcpdft/klassipdft_transsym.py.

What is not supported
    * make_rdm2, make_rdm2s, make_rdm12, make_rdm12s: the active 2-RDM is itself
      an (nk*ncas)**4 array. These raise NotImplementedError; use KLASSI.
    * Neutral charge-transfer states. They have their own class,
      KLASSINeutralCTTransSymm in klassi_neutral_transsym.py, because up to four
      cells differ and the two integral types above are not enough.
    * Several charged spin channels per cell.
    * Shifted or incomplete k-meshes, and active orbitals that translate with
      more than a scalar phase. These are rejected.
"""

from itertools import product

import numpy as np

from pyscf import lib
from pyscf.pbc.lib import kpts_helper

from mrh.my_pyscf.pbc.mcscf.klasci import PBCLASCIChargedTransSymm, PBCLASCINoSymm
from mrh.my_pyscf.pbc.mcscf.klassi import (
    KLASSI, _ProductTransition, _build_translated_matrices, make_charged_states,
)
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
        phase : (nk, nk) phase between Bloch and Wannier orbitals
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
        self.phase = np.einsum('kafa->kf', phase) / ncas
        expected = np.einsum('kf,ab->kafb', self.phase, np.eye(ncas))
        if np.max(abs(phase - expected)) > 1e-8:
            raise ValueError('Active orbitals must be orthonormal at every k-point')

        kconserv = kpts_helper.get_kconserv(las._scf.cell, las._scf.kpts)
        self._ppaa, self._paap = build_cell_pair_eris(las, self.mo_cas, kconserv)
        # (k1, k2) and k3 = 0 fix the last momentum. The phase of cell f depends
        # only on the momentum transfer, so k3 = 0 represents every k3.
        self._phase_f = self.phase[0].conj() * self.phase[kconserv[:, :, 0]]

        ts = TranslationSymm(las.cell, las.kmesh, kpts=las.kpts)
        self.relative = np.array([
            [ts.R_to_i[ts.mod_index(f - g)] for f in ts.R_indices]
            for g in ts.R_indices])
        self._coulomb0 = self._to_cells(self._ppaa, 0, 0)
        self._exchange0 = self._to_cells(self._paap, 0, 0)
        self.h2frag = self._coulomb0[0]

    def _to_cells(self, eri, c, a):
        nkpts, ncas = self.nkpts, self.ncas
        weights = np.multiply.outer(self.phase[:, c].conj(), self.phase[:, a])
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


class PBCLASCICellPair(PBCLASCINoSymm):
    """k-LASCI from CellPairERIs instead of the full integrals.

    The CI vectors of all cells are optimized independently, as in the parent
    class. The orbitals must be translation symmetric. get_h2cas returns a CellPairERIs object. eris can be set beforehand to share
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


for _name in ('get_h2eff', 'ao2mo', '_get_h2eff_df', 'get_h2eff_slice',
              'energy_elec', 'states_energy_elec', 'states_make_casdm2',
              'state_make_casdm2', 'make_casdm2', 'make_casdm2s',
              'make_casdm3', 'make_casdm3s', 'lassi'):
    setattr(PBCLASCICellPair, _name,
            _not_implemented(_name, 'it needs full active-space tensors'))
del _name


class PBCLASCIChargedCellPair(PBCLASCICellPair, PBCLASCIChargedTransSymm):
    """Charged k-LASCI from CellPairERIs.

    The charge breaks translation symmetry, so the neutral cells relax
    differently and all CI vectors are optimized.
    """

    def _check_translation_symmetry(self, mo_coeff, h1e, h2e):
        # CellPairERIs are translation symmetric by construction.
        super()._check_translation_symmetry(mo_coeff, h1e, None)


class CellPairTransition(_ProductTransition):
    """Matrix elements in which most cells are spectators.

    The overlaps of the spectator cells are numbers. They are multiplied
    directly, so einsum only sees the cells the operators act on.
    """

    def contract(self, integrals, operators):
        sign = self.fermion_sign(operators)
        if not sign:
            return 0j
        factor = complex(sign)
        args = [integrals, list(range(integrals.ndim))]
        active = {frag for frag, *_ in operators}
        for frag in range(len(self.norb)):
            local = [(spin, create) for f, spin, create, _ in operators if f == frag]
            tensor = self.local_tensor(frag, local)
            if frag in active:
                args.extend((tensor, [label for f, _, _, label in operators if f == frag]))
            else:
                factor *= tensor.item()
        return factor * np.einsum(*args, [], optimize=True).item()

    def one_electron(self, h1, c, a):
        """Sum over spins of h1[p,q] <p^+ q> with p on cell c and q on cell a."""
        return sum(self.contract(h1, [(c, spin, True, 0), (a, spin, False, 1)])
                   for spin in range(2))

    def two_electron(self, eri, p, q, r, s):
        """Sum over spins of (p q|r s) <p^+ r^+ s q> for orbitals on given cells."""
        return sum(self.contract(eri, [(p, sigma, True, 0), (r, tau, True, 2),
                                       (s, tau, False, 3), (q, sigma, False, 1)])
                   for sigma, tau in product(range(2), repeat=2))


def _density_requests(cells):
    """Overlaps and spin-separated 1-RDMs of the given cells, for prefetch."""
    return [(f, operators) for f in cells
            for operators in ((), ((0, True), (0, False)), ((1, True), (1, False)))]


def cell_pair_matrix_element(h1, eris, ci, nelec_frs, ecore=0, ct_blocks=None):
    """Return a function giving (H, S) between two product states.

    Arguments are as in klassi.build_hamiltonian, with CellPairERIs for h2.
    States may differ by moving one electron between two cells. If they differ by
    moving two electrons, ct_blocks(bra, ket) must return (p, h, h2, p2, direct,
    crossed): the bra has one more electron on each of the cells p and h2 and one
    less on h and p2, with the integrals direct = (p h|h2 p2) and
    crossed = (p p2|h2 h).
    """
    nkpts, ncas = eris.nkpts, eris.ncas
    ncas_sub = np.full(nkpts, ncas)
    nelec_frs = np.asarray(nelec_frs)
    ci = [[np.asarray(c, dtype=complex) for c in row] for row in ci]
    h1 = np.asarray(h1).reshape(nkpts, ncas, nkpts, ncas)
    cache = {}  # Many products have the same CI vectors on the uncharged cells.

    def move_two_electrons(transition, change, bra, ket):
        p, h, h2, p2, direct, crossed = ct_blocks(bra, ket)
        expected = np.zeros(nkpts, dtype=int)
        for cell, step in ((p, 1), (h2, 1), (h, -1), (p2, -1)):
            expected[cell] += step
        if not np.array_equal(change, expected):
            raise ValueError("charge-transfer cells do not match the electron counts")
        # The factor 1/2 cancels against the exchange of both electrons. If two
        # cells coincide, direct and crossed count the same terms twice.
        weight = 1 / ((1 + (p == h2)) * (1 + (h == p2)))
        return weight * (transition.two_electron(direct, p, h, h2, p2)
                         + transition.two_electron(crossed, p, p2, h2, h))

    def matrix_element(bra, ket):
        transition = CellPairTransition(
            [row[bra] for row in ci], [row[ket] for row in ci], ncas_sub,
            nelec_frs[:, bra], nelec_frs[:, ket], cache)
        change = nelec_frs[:, bra].sum(axis=1) - nelec_frs[:, ket].sum(axis=1)
        overlap = transition.contract(np.asarray(1.), [])
        value = ecore * overlap
        if not np.any(change):
            # The factor 1/2 cancels against the exchange of both electrons,
            # except when all four orbitals are on one cell.
            if np.array_equal(nelec_frs[:, bra], nelec_frs[:, ket]):
                transition.prefetch(_density_requests(range(nkpts)))
            for g in range(nkpts):
                coulomb, exchange = eris.coulomb(g, g), eris.exchange(g, g)
                value += transition.one_electron(h1[g, :, g], g, g)
                value += .5 * transition.two_electron(coulomb[g], g, g, g, g)
                for f in range(g):
                    value += transition.two_electron(coulomb[f], g, g, f, f)
                    value += transition.two_electron(exchange[f], g, f, f, g)
            return value, overlap
        if abs(change).sum() == 4 and ct_blocks is not None:
            return value + move_two_electrons(transition, change, bra, ket), overlap
        if sorted(change[change != 0]) != [-1, 1]:
            raise ValueError("states must differ by moving one electron between two cells")
        # The bra has one more electron on cell c and one less on cell a.
        c, a = int(np.argmax(change)), int(np.argmin(change))
        coulomb, exchange = eris.coulomb(c, a), eris.exchange(c, a)
        transition.prefetch(_density_requests(
            f for f in range(nkpts) if f not in (c, a)
            and np.array_equal(nelec_frs[f, bra], nelec_frs[f, ket])))
        value += transition.one_electron(h1[c, :, a], c, a)
        for f in range(nkpts):
            value += transition.two_electron(coulomb[f], c, a, f, f)
            # For f = c or a this is the Coulomb term with electrons exchanged.
            if f != c and f != a:
                value += transition.two_electron(exchange[f], c, f, f, a)
        return value, overlap

    return matrix_element


class CellTransition:
    """Local transition tensors of <i,0|O|j,d> for two charged product states.

    State (j,d) has local root j and is moved by the lattice vector of cell d;
    i and j are the arguments bra and ket. O is either
    a^+_s a_s or the opposite-spin pair operator a^+_s a^+_o a_o a_s, where o is
    the spin opposite to s. The second one gives the on-top pair density. Pairs
    of equal spin vanish at a single point. A term that flips the spin of a cell
    vanishes too, because every cell has the same M_S in all states. So there are
    no exchange integrals or tensors here.

    d = 0 (no electron moves):
        dm1s : (2, nk, n, n), <p^+ q> of every cell
        dm2ab : (nk, n, n, n, n), one-cell <p^+_a r^+_b s_b q_a> as [f,p,q,r,s]
        spectators : None for i = j. Two roots i != j are orthogonal on the charged
            cell and equal elsewhere, so an operator must act on the charged cell.
            Then dm1s and dm2ab are zero on all other cells, and spectators has
            the dm1s of these cells, (2, nk, n, n), zero on the charged cell.
    d != 0 (one electron moves to cell x from cell y):
        x, y, spin : the bra has one more electron of this spin on x and one less
            on y. spin is None if the states differ by more than one electron
            move, as for some high-spin charged cells; every element is then zero.
        create, destroy : (n,) factors of a^+_s on x and a_s on y, with the
            fermion sign of the hop in create
        overlap : product of the overlaps of all other cells
        dm1 : (nk, n, n), <r^+_o s_o> of every other cell times the overlaps of
            the remaining cells; zero for x and y
        create3 : (n, n, n), <p^+_s r^+_o s_o> on x as [r,s,p], times overlap
        destroy3 : (n, n, n), <r^+_o s_o q_s> on y as [r,s,q], times overlap
      so that
        <a^+_s a_s> = create * destroy * overlap
        <a^+_s a^+_o a_o a_s> = create * dm1 * destroy
                                + create3 * destroy + create * destroy3
    """

    def __init__(self, lsi, d, bra=0, ket=0, cache=None):
        # cache: dict shared by all CellTransitions of the same CI vectors
        nkpts, n = lsi.nkpts, int(lsi.ncas_sub[0])
        self.d, self.bra, self.ket = d, bra, ket
        self.spectators = None
        bra, ket = bra * nkpts, ket * nkpts + d
        transition = CellPairTransition(
            [np.asarray(row[bra], dtype=complex) for row in lsi.ci],
            [np.asarray(row[ket], dtype=complex) for row in lsi.ci],
            lsi.ncas_sub, lsi.nelec_frs[:, bra], lsi.nelec_frs[:, ket], cache)
        local = transition.local_tensor
        if d == 0:
            density = [((s, True), (s, False)) for s in range(2)]
            pair_density = ((0, True), (1, True), (1, False), (0, False))
            transition.prefetch([(f, ops) for f in range(nkpts) for ops in density])
            self.dm1s = np.array([[local(f, ops) for f in range(nkpts)] for ops in density])
            cells = range(nkpts)
            if self.bra != self.ket:
                charged = lsi.charged_states[0].ref_cell
                cells = [charged]
                self.spectators = self.dm1s.copy()
                self.spectators[:, charged] = 0
                self.dm1s[:, np.arange(nkpts) != charged] = 0
            self.dm2ab = np.zeros((nkpts,) + (n,) * 4, dtype=complex)
            for f in cells:
                self.dm2ab[f] = local(f, pair_density).transpose(0, 3, 1, 2)
            return

        change = lsi.nelec_frs[:, bra] - lsi.nelec_frs[:, ket]
        self.spin = None
        if abs(change).sum() != 2:
            return
        (x, spin), = np.argwhere(change == 1)
        (y, _), = np.argwhere(change == -1)
        self.x, self.y, self.spin = x, y, spin = int(x), int(y), int(spin)
        pair = [(1 - spin, True), (1 - spin, False)]
        first, last = (x, spin, True, 0), (y, spin, False, 1)
        hop_sign = transition.fermion_sign([first, last])

        def sign(cell):
            # Zero if cell x or y has no electron of the opposite spin
            return transition.fermion_sign(
                [first, (cell, 1 - spin, True, 2), (cell, 1 - spin, False, 3), last])

        others = [f for f in range(nkpts) if f not in (x, y)]
        transition.prefetch(
            [(f, ops) for f in others for ops in ([], pair)]
            + [(x, [(spin, True)]), (x, [(spin, True)] + pair),
               (y, [(spin, False)]), (y, pair + [(spin, False)])])
        overlaps = np.array([local(f, []).item() for f in others], dtype=complex)
        self.overlap = np.prod(overlaps)
        self.create = hop_sign * local(x, [(spin, True)])
        self.destroy = local(y, [(spin, False)])
        self.dm1 = np.zeros((nkpts, n, n), dtype=complex)
        for i, f in enumerate(others):
            # Do not divide by the overlap of cell f, which may be zero.
            self.dm1[f] = local(f, pair) * np.prod(np.delete(overlaps, i))
        self.create3 = (sign(x) * self.overlap
                        * local(x, [(spin, True)] + pair).transpose(1, 2, 0))
        # hop_sign cancels the one in create.
        self.destroy3 = (sign(y) * hop_sign * self.overlap
                         * local(y, pair + [(spin, False)]))


class KLASSITransSymm(KLASSI):
    """Charged k-LASSI without the full active-space two-electron integrals.

    Same arguments and results as KLASSI(las, ..., trans_symm=True). las may
    also be a kLASSCF(trans_sym=True) object. See the note at the top of this
    module for what is and is not supported.

    One charged product is optimized and translated to all cells. With nroots > 1
    the same is done for the lowest nroots CI roots of the charged cell. The rows
    of H and S for cell zero are built from CellPairERIs and give all other rows by
    translation. verbose >= DEBUG computes every element independently.
    """

    def __init__(self, las, charge=1, charged_spin=None, charged_spin_mult=None, *,
                 trans_symm=True, nroots=1):
        super().__init__(las, charge, charged_spin, charged_spin_mult,
                         trans_symm=trans_symm, nroots=nroots)
        if not self.trans_symm:
            raise ValueError("KLASSITransSymm requires trans_symm=True; use KLASSI otherwise")

    def _solve_charged_states(self):
        def factory(*args, trans_symm, **kwargs):
            return PBCLASCIChargedCellPair(*args, **kwargs)

        return make_charged_states(
            self._las, self.charge, mo_coeff=self.mo_coeff,
            charged_spin=self.charged_spin, charged_spin_mult=self.charged_spin_mult,
            trans_symm=True, factory=factory)

    def _get_integrals(self):
        # The charged k-LASCI has already built the integrals of these orbitals.
        state, = self.charged_states
        h1, ecore = state.h1e_for_cas(mo_coeff=self.mo_coeff)
        eris = state.get_h2cas(self.mo_coeff)
        state.eris = None
        return ecore, h1, eris

    def _build_hamiltonian(self, ecore, h1, eris):
        element = cell_pair_matrix_element(h1, eris, self.ci, self.nelec_frs, ecore)
        return _build_translated_matrices(
            element, self._las.kmesh, self.nelec_frs.shape[1],
            self.verbose >= lib.logger.DEBUG)


for _name in ('make_rdm2', 'make_rdm2s', 'make_rdm12', 'make_rdm12s',
              'make_casdm2', 'make_casdm2s', 'make_casdm12', 'make_casdm12s'):
    setattr(KLASSITransSymm, _name, _not_implemented(
        _name, 'the active 2-RDM has the size of the full integrals; use KLASSI'))
del _name

kLASSITransSymm = KLASSITransSymm
