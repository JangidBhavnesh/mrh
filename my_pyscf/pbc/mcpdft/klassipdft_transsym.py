"""kLASSI-PDFT for KLASSITransSymm, without the active 2-RDM.

kLASSIPDFT builds the (nk*ncas)**4 active 2-RDM of every state. It is used for the
on-top pair density and, with hybrid functionals, for the cumulant energy. Neither
needs it:

On-top pair density
    Pi(r) = <a^+_a(r) a^+_b(r) b(r) a(r)> has only opposite-spin pairs. Between
    two charged products it is a sum of products of one-cell tensors, given by
    klassi_transsym.CellTransition. The state has a definite momentum, so

        Pi_K(r) = sum_d w_K(d) Q_d(r),    Q_d(r) = sum_c <c|Pi(r)|c + d>

    and Q_d is the same for all momenta. One pass over the grid gives the on-top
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
from mrh.my_pyscf.pbc.mcpdft.klassipdft import kLASSIPDFT
from mrh.my_pyscf.pbc.mcscf.klassi_transsym import CellTransition, KLASSITransSymm
from mrh.my_pyscf.pbc.util.transym import TranslationSymm
from mrh.my_pyscf.pbc.util.wannier import get_wannier_orbs

# Author: Bhavnesh Jangid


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
        # <0|O|-d> gives the complex conjugate of <0|O|d> after summing over cells.
        distances = [d for d in range(nkpts) if d <= inverse[d]]
        self.transitions = [CellTransition(lsi, d) for d in distances]
        # Real part only: weights are doubled if -d is a different cell.
        double = np.array([1. if d == inverse[d] else 2. for d in distances])
        self.weights = np.stack([
            np.einsum('cs,cs->s', si.conj(), si[self.moved[d]])
            for d in distances]) * double[:, None] / nkpts
        active = np.asarray(lsi.mo_coeff)[:, :, las.ncore:las.ncore + ncas]
        phase = get_wannier_orbs(las._scf, las.kmesh, active)[-1]
        phase = phase.reshape(nkpts, ncas, nkpts, ncas)
        self.phase = np.einsum('kafa->kf', phase) / ncas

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

    def ontop_density(self, orbitals):
        """Active part of Pi(r) for all states, shape (nstates, ngrids).

        orbitals has shape (ngrids, nk, n): Wannier orbitals of every cell.
        """
        ngrids, nkpts, n = orbitals.shape
        conj = orbitals.conj()
        # The first index pair of every tensor is a^+ a on one cell.
        pairs = (conj[:, :, :, None] * orbitals[:, :, None, :]).reshape(ngrids, nkpts, n*n)
        result = np.zeros((self.nstates, ngrids))
        for transition, weight in zip(self.transitions, self.weights):
            if transition.d == 0:
                density = self._diagonal(transition, pairs)
            elif transition.spin is not None:
                density = self._hopping(transition, pairs, conj, orbitals)
            else:
                continue
            result += np.multiply.outer(weight, density).real
        return result

    def _cell_densities(self, dm1, pairs):
        """sum_f of dm1[f] placed on cell f, for all lattice vectors of the state."""
        ngrids, nkpts, npair = pairs.shape
        moved = np.empty((nkpts, npair, nkpts), dtype=complex)
        for c in range(nkpts):
            moved[self.moved[c], :, c] = dm1.reshape(nkpts, npair)
        return pairs.reshape(ngrids, -1) @ moved.reshape(-1, nkpts)

    def _diagonal(self, transition, pairs):
        npair = self.ncas**2
        alpha, beta = (self._cell_densities(dm1, pairs) for dm1 in transition.dm1s)
        # Replace the product of densities within one cell by the exact pair term.
        # It is summed over cells first, because every cell is visited anyway.
        dm1a, dm1b = transition.dm1s.reshape(2, self.nkpts, npair)
        local = transition.dm2ab.sum(axis=0).reshape(npair, npair)
        local = local - dm1a.T @ dm1b
        return (np.einsum('gc,gc->g', alpha, beta)
                + np.einsum('gfp,gfp->g', pairs @ local, pairs))

    def _hopping(self, transition, pairs, conj, orbitals):
        x, y = self.moved[:, transition.x], self.moved[:, transition.y]
        create = (conj @ transition.create)[:, x]
        destroy = (orbitals @ transition.destroy)[:, y]
        density = self._cell_densities(transition.dm1, pairs)
        result = np.einsum('gc,gc,gc->g', create, density, destroy)
        npair = self.ncas**2
        create3 = pairs @ transition.create3.reshape(npair, -1)
        create3 = np.einsum('gfp,gfp->gf', create3, conj)[:, x]
        destroy3 = pairs @ transition.destroy3.reshape(npair, -1)
        destroy3 = np.einsum('gfp,gfp->gf', destroy3, orbitals)[:, y]
        return (result + np.einsum('gc,gc->g', create3, destroy)
                + np.einsum('gc,gc->g', create, destroy3))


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
        ot, lsi = self.otfnal, self.lsi
        energies = np.zeros(states.nstates)
        if ot.xctype == 'HF':
            return energies
        if ot.Pi_deriv > 0:
            raise NotImplementedError("fully translated functionals need the gradient "
                                      "of the on-top pair density")
        ni, nkpts, n = ot._numint, lsi.nkpts, states.ncas
        ncore = lsi._las.ncore
        active = np.asarray(lsi.mo_coeff)[:, :, ncore:ncore + n]
        nao = active.shape[1]
        evaluators = [[ni._gen_rho_evaluator(ot.cell, dm, 1, False)[0] for dm in spins]
                      for spins in dm1s]
        # Products of two orbitals on a grid point: nk*n*n complex numbers
        rows = max(1, min(4096, int(.25e6 * lsi.max_memory / (32 * nkpts * n**2))))
        for ao_k1, ao_k2, mask, weight, _ in ni.block_loop(
                ot.cell, ot.grids, nao, deriv=ot.dens_deriv, kpts=np.asarray(ot.kpts),
                max_memory=lsi.max_memory):
            ao = np.asarray(ao_k2)
            if ao.ndim == 4:
                ao = ao[:, 0]
            bloch = np.stack([ao[k] @ active[k] for k in range(nkpts)])
            pair_density = np.empty((states.nstates, len(weight)))
            for start in range(0, len(weight), rows):
                points = slice(start, start + rows)
                wannier = np.einsum('kgp,kf->gfp', bloch[:, points], states.phase,
                                    optimize=True) / np.sqrt(nkpts)
                pair_density[:, points] = states.ontop_density(wannier)
            for state, make_rho in enumerate(evaluators):
                rho = np.asarray([make(0, ao_k1, mask, ot.xctype).real for make in make_rho])
                density = rho[:, 0] if rho.ndim == 3 else rho
                # Active density of each spin, as part of the total density
                spin_active = np.asarray([
                    np.einsum('kgp,kpq,kgq->g', bloch, dm, bloch.conj(), optimize=True).real
                    for dm in casdm1s[state]]) / nkpts
                # Core electrons are uncorrelated: only active pairs differ from
                # the product of the spin densities.
                pi = density[0] * density[1] - spin_active[0] * spin_active[1]
                pi = pi + pair_density[state]
                if rho.ndim == 2:
                    rho = rho[:, None]
                energies[state] += ot.eval_ot(
                    rho, pi[None], dderiv=0, weights=weight)[0].dot(weight)
        return energies
