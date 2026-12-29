"""kLASSI-PDFT for KLASSITransSymm, without the active 2-RDM.

kLASSIPDFT builds the (nk*ncas)**4 active 2-RDM of every state. It is used for the
on-top pair density and, with hybrid functionals, for the cumulant energy. Neither
needs it:

On-top pair density
    Pi(r) = <a^+_a(r) a^+_b(r) b(r) a(r)> has only opposite-spin pairs. Between
    two charged products it is a sum of products of one-cell tensors, given by
    klassi_transsym.CellTransition. The state has a definite momentum, so

        Pi_K(r) = sum_ijd w_K,ij(d) Q_ij,d(r)
        Q_ij,d(r) = sum_c <i,c|Pi(r)|j,c + d>

    where i and j are local roots of the charged cell, and Q is the same for all
    momenta. One pass over the grid gives the on-top
    energies of the whole band structure.

Hybrid functionals
    The k-LASSI energy already contains the exchange and cumulant energies. With
    the same fraction h of both, as in tPBE0, the wave function part is

        (1 - h) (V_nn + E_1 + E_j) + h E_kLASSI

    so no exchange matrix is built. Different fractions are not supported.

Only translated functionals are supported, as in kLASSIPDFT: fully translated ones
need the gradient of the on-top pair density.
"""

import numpy as np

from pyscf.lib import logger

from mrh.my_pyscf.pbc.mcpdft import _dms
from mrh.my_pyscf.pbc.mcpdft.klaspdft_transsym import energy_ot, get_cell_phases
from mrh.my_pyscf.pbc.mcpdft.klassipdft import kLASSIPDFT
from mrh.my_pyscf.pbc.mcscf.klassi_transsym import CellTransition, KLASSITransSymm
from mrh.my_pyscf.pbc.util.transym import TranslationSymm

# Author: Bhavnesh Jangid


class _UniqueTensors:
    """List of arrays in which equal arrays are stored once."""

    def __init__(self):
        self.values, self._index = [], {}

    def add(self, tensor):
        """Return the position of the tensor in values."""
        key = np.ascontiguousarray(tensor).tobytes()
        if key not in self._index:
            self._index[key] = len(self.values)
            self.values.append(tensor)
        return self._index[key]

    def add_rows(self, tensors):
        """Add every nonzero tensor of one cell; return pairs (cell, position)."""
        return tuple((f, self.add(tensor)) for f, tensor in enumerate(tensors) if tensor.any())

    def stack(self, npair):
        """All tensors in the basis of _pair_products, shape (npair, number)."""
        if not self.values:
            return np.zeros((npair, 0), dtype=complex)
        return _real_pairs(np.stack([v.ravel() for v in self.values], axis=1))


def _pair_products(orbitals):
    """Products conj(phi_p) phi_q as n*n real numbers, shape (..., n*n).

    The diagonal and the upper triangle of an n x n matrix contain the real parts, for
    p <= q, and the lower triangle the imaginary parts, for (q, p) with p < q.
    """
    n = orbitals.shape[-1]
    real, imag = orbitals.real, orbitals.imag
    p, q = np.triu_indices(n)
    s, r = np.tril_indices(n, -1)
    result = np.empty(orbitals.shape[:-1] + (n, n))
    result[..., p, q] = real[..., p] * real[..., q] + imag[..., p] * imag[..., q]
    result[..., s, r] = real[..., r] * imag[..., s] - imag[..., r] * real[..., s]
    return result.reshape(orbitals.shape[:-1] + (n * n,))


def _real_pairs(tensor):
    """Transform the first axis, a pair (p, q), to the basis of _pair_products."""
    n = int(round(np.sqrt(len(tensor))))
    tensor = np.asarray(tensor).reshape(n, n, -1)
    swapped = tensor.swapaxes(0, 1)
    upper, lower = tensor + swapped, 1j * (swapped - tensor)
    result = np.where(np.triu(np.ones((n, n)), 1)[:, :, None] > 0, upper, lower)
    result[np.arange(n), np.arange(n)] = tensor[np.arange(n), np.arange(n)]
    return result.reshape(n * n, -1)


def _real_product(pairs, tensor):
    """pairs @ tensor for real pairs and a complex tensor."""
    flat = pairs.reshape(-1, pairs.shape[-1])
    result = np.empty((len(flat), tensor.shape[1]), dtype=complex)
    result.real = flat @ np.ascontiguousarray(tensor.real)
    result.imag = flat @ np.ascontiguousarray(tensor.imag)
    return result.reshape(pairs.shape[:-1] + (-1,))


def _weighted_sum(values, weights):
    """Real part of sum_t weights[t, state] values[t, grid], shape (nstates, ngrids)."""
    return weights.real.T @ values.real - weights.imag.T @ values.imag


class MomentumStates:
    """Densities and on-top pair densities of momentum states of KLASSITransSymm.

    si holds one normalized state per column, in the basis of charged products.
    Every column must have a definite total momentum, as from kernel_kpts.
    """

    def __init__(self, lsi, si):
        las = lsi._las
        self.nkpts, self.ncas = nkpts, ncas = lsi.nkpts, las.ncas
        si = np.asarray(si)
        self.nstates = si.shape[1]
        ts = TranslationSymm(las.cell, las.kmesh, kpts=las.kpts)
        cells = ts.R_indices
        # moved[c, f] is cell f moved by the lattice vector of cell c.
        self.moved = np.array([[ts.R_to_i[ts.mod_index(f + c)] for f in cells]
                               for c in cells])
        inverse = np.array([ts.R_to_i[ts.mod_index(-c)] for c in cells])
        # Products are ordered by local root and then by cell.
        si = si.reshape(-1, nkpts, self.nstates)
        nroots = len(si)
        # <j,0|O|i,-d> gives the complex conjugate of <i,0|O|j,d> after summing over
        # cells. Real part only: weights are doubled if these two are different.
        self.transitions, self.weights = [], []
        cache = {}  # The uncharged cells have the same CI vectors for all roots.
        for d, i, j in np.ndindex(nkpts, nroots, nroots):
            reverse = (inverse[d], j, i)
            if (d, i, j) > reverse:
                continue
            double = 1. if (d, i, j) == reverse else 2.
            self.transitions.append(CellTransition(lsi, d, i, j, cache))
            self.weights.append(double / nkpts * np.einsum(
                'cs,cs->s', si[i].conj(), si[j][self.moved[d]]))
        active = np.asarray(lsi.mo_coeff)[:, :, las.ncore:las.ncore + ncas]
        self.phase = get_cell_phases(las, active)
        self._collect_tensors()

    def make_casdm1s_kpts(self):
        """Return active 1-RDMs <q^+ p>, shape (nstates, 2, nk, n, n)."""
        nkpts, n = self.nkpts, self.ncas
        dm1s = np.zeros((self.nstates, 2, nkpts, n, n), dtype=complex)
        for transition, weight in zip(self.transitions, self.weights):
            block = np.zeros((2, nkpts, n, n), dtype=complex)
            if transition.d == 0:
                block[:] = transition.dm1s.sum(axis=1)[:, None]
            elif transition.spin is not None:
                hop = np.outer(transition.create, transition.destroy) * transition.overlap
                bloch = self.phase[:, transition.x].conj() * self.phase[:, transition.y]
                block[transition.spin] = nkpts * bloch[:, None, None] * hop
            # The terms for d and -d are Hermitian conjugates.
            block = np.multiply.outer(weight, block)
            dm1s += .5 * (block + block.conj().swapaxes(-1, -2))
        return dm1s.swapaxes(-1, -2)

    def _collect_tensors(self):
        """Sort the tensors for ontop_density, keeping equal ones only once.

        Tensors of a hop belong to one charged cell, so they depend on one of the two
        local roots, and those of the uncharged cells are the same for all roots.
        """
        npair = self.ncas**2
        self._hops, self._hop_weights = [], []
        same, same_weights = [], []
        hops = {}
        for transition, weight in zip(self.transitions, self.weights):
            if transition.d == 0:
                same.append(transition)
                same_weights.append(weight)
            elif transition.spin is not None:
                hops.setdefault(transition.d, []).append((transition, weight))

        # No electron moves: densities of every cell and one-cell pair densities
        columns, pair_tensors, terms = _UniqueTensors(), [], []
        for transition in same:
            dm1s = transition.dm1s.reshape(2, self.nkpts, npair)
            local = transition.dm2ab.sum(axis=0).reshape(npair, npair)
            others = None
            if transition.spectators is None:
                # Replace the product of densities within one cell by the exact pair
                # term. It is summed over cells first: every cell is visited anyway.
                local = local - dm1s[0].T @ dm1s[1]
            else:
                # Different roots: one electron on the charged cell, the other
                # elsewhere, or both on the charged cell
                others = [columns.add_rows(dm) for dm in transition.spectators]
            terms.append(([columns.add_rows(dm) for dm in transition.dm1s], others))
            pair_tensors.append(_real_pairs(_real_pairs(local).T))
        self._same = (columns.stack(npair), pair_tensors, terms)
        self._same_weights = np.array(same_weights)

        for group in hops.values():
            density, create, destroy = (_UniqueTensors() for _ in range(3))
            terms = [(density.add_rows(t.dm1),
                      create.add(np.concatenate([t.create[None], t.create3.reshape(npair, -1)])),
                      destroy.add(np.concatenate([t.destroy[None], t.destroy3.reshape(npair, -1)])))
                     for t, _ in group]
            self._hops.append((
                self.moved[:, group[0][0].x], self.moved[:, group[0][0].y],
                density.stack(npair),
                *[(np.array([v[0] for v in side.values]),
                   np.concatenate([_real_pairs(v[1:]) for v in side.values], axis=1))
                  for side in (create, destroy)], terms))
            self._hop_weights.append(np.array([weight for _, weight in group]))

    def ontop_density(self, orbitals):
        """Active part of Pi(r) for all states, shape (nstates, ngrids).

        orbitals has shape (ngrids, nk, n): Wannier orbitals of every cell. It can be
        called from several threads.
        """
        ngrids, nkpts, n = orbitals.shape
        conj = orbitals.conj()
        # The first index pair of every tensor is a^+ a on one cell. These pairs are
        # Hermitian matrices, stored as n*n real numbers.
        pairs = _pair_products(orbitals)
        result = _weighted_sum(self._same_cells(pairs), self._same_weights)
        for hop, weights in zip(self._hops, self._hop_weights):
            result += _weighted_sum(self._hopping(hop, pairs, conj, orbitals), weights)
        return result

    def _cell_density(self, rows, values):
        """sum_f of the 1-RDM of cell f placed on f, for all lattice vectors of the state.

        rows has the cells f and positions in the last axis of values, the densities
        (ngrids, nk, number of 1-RDMs) of every 1-RDM on every cell.
        """
        density = np.zeros(values.shape[:2], dtype=complex)
        for f, column in rows:
            density += values[:, self.moved[:, f], column]
        return density

    def _same_cells(self, pairs):
        """Q_ij,0(r) for all pairs of roots, without the weights."""
        columns, pair_tensors, terms = self._same
        densities = _real_product(pairs, columns)
        cache = {}

        def density(rows):
            if rows not in cache:
                cache[rows] = self._cell_density(rows, densities)
            return cache[rows]

        flat = pairs.reshape(-1, pairs.shape[-1])
        values = []
        for (dm1s, others), tensor in zip(terms, pair_tensors):
            alpha, beta = (density(rows) for rows in dm1s)
            if others is None:
                value = np.einsum('gc,gc->g', alpha, beta)
            else:
                value = (np.einsum('gc,gc->g', alpha, density(others[1]))
                         + np.einsum('gc,gc->g', density(others[0]), beta))
            # The imaginary part vanishes for equal roots: its weight is real.
            local = np.einsum('xp,xp->x', flat @ tensor.real, flat)
            if others is not None:
                local = local + 1j * np.einsum('xp,xp->x', flat @ tensor.imag, flat)
            values.append(value + local.reshape(pairs.shape[:2]).sum(axis=1))
        return np.array(values)

    def _hopping(self, hop, pairs, conj, orbitals):
        """Q_ij,d(r) of one distance d for all pairs of roots, without the weights."""
        x, y, columns, (create, create3), (destroy, destroy3), terms = hop
        ngrids, nkpts, n = orbitals.shape
        densities = _real_product(pairs, columns)
        densities = {rows: self._cell_density(rows, densities) for rows, _, _ in terms}

        def on_cells(tensor, tensor3, orbital, cells):
            one = orbital @ tensor.T
            three = _real_product(pairs, tensor3).reshape(ngrids, nkpts, -1, n)
            three = np.einsum('gfip,gfp->gfi', three, orbital)
            return one[:, cells], three[:, cells]

        c1, c3 = on_cells(create, create3, conj, x)
        d1, d3 = on_cells(destroy, destroy3, orbitals, y)
        values = []
        for rows, i, j in terms:
            values.append(
                np.einsum('gc,gc->g', c1[:, :, i], densities[rows] * d1[:, :, j] + d3[:, :, j])
                + np.einsum('gc,gc->g', c3[:, :, i], d1[:, :, j]))
        return np.array(values)


class kLASSIPDFTTransSymm(kLASSIPDFT):
    """kLASSI-PDFT on a KLASSITransSymm object, for all momenta in one pass.

    Same arguments and results as kLASSIPDFT.
    """

    def __init__(self, lsi, ot, **kwargs):
        if not isinstance(lsi, KLASSITransSymm):
            raise TypeError("kLASSIPDFTTransSymm requires a KLASSITransSymm object")
        super().__init__(lsi, ot, **kwargs)

    def _energy_components(self, block, state):
        si = block["si"][:, [state]]
        energies = self._block_energies([dict(block, si=si, e_tot=block["e_tot"][[state]])])
        return tuple(value[0] for value in energies[0])

    def _block_energies(self, blocks):
        lsi, reference = self.lsi, self._pdft
        si = np.concatenate([block["si"] for block in blocks], axis=1)
        norm = np.einsum('cs,cd,ds->s', si.conj(), lsi.ovlp, si).real
        states = MomentumStates(lsi, si / np.sqrt(norm))
        casdm1s = states.make_casdm1s_kpts()
        dm1s = np.stack([_dms.casdm1s_kpts_to_dm1s(reference, dm, lsi.mo_coeff, reference.ncore)
                         for dm in casdm1s])
        e_mcscf = np.concatenate([block["e_tot"] for block in blocks]).real
        e_mcwfn = self._energy_mcwfn(dm1s, e_mcscf)
        e_ot = self._energy_ot(states, casdm1s, dm1s)
        labels = [(block["target_k"], state) for block in blocks
                  for state in range(block["si"].shape[1])]
        for (target_k, state), e_wfn, e_top in zip(labels, e_mcwfn, e_ot):
            logger.note(reference, "kLASSI-PDFT target_k %d state %d E = %.12f E_ot = %.12f",
                        target_k, state, e_wfn + e_top, e_top)
        edges = np.cumsum([block["si"].shape[1] for block in blocks])[:-1]
        return list(zip(*(np.split(value, edges)
                          for value in (e_mcwfn + e_ot, e_ot, e_mcwfn))))

    def _energy_mcwfn(self, dm1s, e_mcscf):
        """V_nn + E_1 + E_j + hyb (E_x + E_c) per cell for all states."""
        reference, ot = self._pdft, self.otfnal
        mf, nkpts = reference._scf, self.lsi.nkpts
        hyb_x, hyb_c = ot._numint.rsh_and_hybrid_coeff(ot.otxc, reference.cell.spin)[2]
        if abs(hyb_x - hyb_c) > 1e-10:
            raise NotImplementedError("kLASSI-PDFT with translation symmetry requires equal "
                                      "exchange and correlation hybrid fractions")
        dm1 = dm1s.sum(axis=1)
        hcore = np.asarray(reference.get_hcore(kpts=reference.kpts))
        vj = np.stack([mf.get_jk(reference.cell, dm_kpts=dm, kpts=reference.kpts,
                                 hermi=1, with_k=False)[0] for dm in dm1])
        classical = (reference.energy_nuc() + np.einsum(
            'skij,skji->s', hcore + .5 * vj, dm1) / nkpts).real
        # e_mcscf = classical + E_x + E_c
        return (1 - hyb_c) * classical + hyb_c * e_mcscf

    def _energy_ot(self, states, casdm1s, dm1s):
        """On-top energies per cell for all states, from one loop over the grid."""
        lsi = self.lsi
        ncore = lsi._las.ncore
        active = np.asarray(lsi.mo_coeff)[:, :, ncore:ncore + states.ncas]
        return energy_ot(self.otfnal, states, active, casdm1s, dm1s, lsi.max_memory)
