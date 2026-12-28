"""Neutral periodic LAS state interaction with nearest-neighbor singlet CT."""

import numpy as np
from pyscf import lib

from mrh.my_pyscf.pbc.mcscf import klassi_trans
from mrh.my_pyscf.pbc.mcscf.klasci import PBCLASCINoSymm, kLASCI
from mrh.my_pyscf.pbc.mcscf.klassi import (
    _apply_local, _build_full_matrices, _product_matrix_elements, diagonalize, ham_2q,
)
from mrh.my_pyscf.pbc.util.transym import TranslationSymm


def _spin_flip(ci, norb, counts, source_spin):
    """Apply the local spin ladder operator to a doublet component."""
    intermediate = counts.copy()
    intermediate[source_spin] -= 1
    return sum(_apply_local(
        _apply_local(ci, norb, counts, source_spin, False, orbital),
        norb, intermediate, 1 - source_spin, True, orbital)
        for orbital in range(norb))


class KLASSINeutralCT(lib.StreamObject):
    """Mix a neutral LAS product with nearest-neighbor singlet CT states.

    The converged reference has one singlet fragment per primitive cell.
    Neighbors are along the sampled primitive axes, with equivalent directions
    deduplicated on the finite mesh. Orbitals are fixed throughout. For each
    directed pair, optimize an opposite-spin doublet product and form its
    singlet combination with the spin-ladder partner.

    kernel() returns sorted energies in Ha per cell. By default ham, ovlp, and
    si describe the full real-space problem. With trans_symm=True, solve one
    CT representative per direction and store the Fourier-transformed matrices
    and eigenvectors in k_results, in the reference k-point order.
    """

    def __init__(self, las, *, trans_symm=False):
        if not isinstance(las, PBCLASCINoSymm) or getattr(las, 'charge', 0):
            raise TypeError("supply a neutral kLASCI or kLASSCF reference")
        if not isinstance(trans_symm, (bool, np.bool_)):
            raise TypeError("trans_symm must be a boolean")
        self._las = las
        self.trans_symm = bool(trans_symm)
        self.verbose, self.stdout = las.verbose, las.stdout
        self._lattice = TranslationSymm(las.cell, las.kmesh, las.kpts)
        directions = {}
        for axis, size in enumerate(las.kmesh):
            if size > 1:
                direction = np.eye(3, dtype=int)[axis]
                for step in (direction, -direction):
                    directions.setdefault(self._lattice.mod_index(step), tuple(step))
        self.directions = tuple(directions.values())
        self.pairs = tuple(
            (hole, self._lattice.R_to_i[self._lattice.mod_index(origin + step)])
            for step in self.directions
            for hole, origin in enumerate(self._lattice.R_indices))
        self._clear_results()

    def _clear_results(self):
        self.ham = self.ovlp = self.si = self.k_results = self.e_tot = None
        self.e_tot_supercell = self.ct_states = None
        self.converged = False

    def _make_lasci(self, *args, **kwargs):
        return kLASCI(*args, **kwargs)

    def _solve_pair(self, hole, particle):
        las = self._las
        state = self._make_lasci(las._scf, las.ncas, las.nelecas, ncore=las.ncore,
                                 spin_mult=1, kmesh=las.kmesh, kpts=las.kpts)
        state.nelecas_sub[hole, 1] -= 1
        state.nelecas_sub[particle, 1] += 1
        for cell in (hole, particle):
            state.fciboxes[cell] = state._init_fcibox(2, state.nelecas_sub[cell])
        for attr in ('verbose', 'stdout', 'max_memory', 'conv_tol_grad',
                     'conv_tol_self', 'max_cycle_macro'):
            setattr(state, attr, getattr(las, attr))
        state.kernel(las.mo_coeff.copy())
        if not state.converged:
            raise RuntimeError(f"CT kLASCI did not converge for pair ({hole}, {particle})")
        return state

    def _singlet_components(self, state, hole, particle):
        ci = [row[0] for row in state.ci]
        counts = state.get_nelec_frs()[:, 0]
        partner_ci = ci.copy()
        partner_counts = counts.copy()
        for cell, source_spin in ((hole, 0), (particle, 1)):
            partner_ci[cell] = _spin_flip(ci[cell], state.ncas_sub[cell],
                                          counts[cell], source_spin)
            partner_counts[cell] = counts[cell, ::-1]
        weight = 1 / np.sqrt(2)
        return [(ci, counts, weight), (partner_ci, partner_counts, -weight)]

    def _translate_components(self, components, permutation, phases):
        translated = []
        for ci, counts, weight in components:
            ci_t, counts_t, phase = klassi_trans.translate_product(
                ci, counts, permutation, phases, copy=False)
            translated.append((ci_t, counts_t, weight * phase))
        return translated

    def _neutral_momentum(self, neutral, translations):
        ci, counts, _ = neutral
        scaled_kpts = self._las.cell.get_scaled_kpts(self._las.kpts)
        phases = []
        for permutation, orbital_phases in translations:
            result = klassi_trans.project_translation(
                [[c] for c in ci], counts[:, None, :], permutation, orbital_phases)
            if result['closure_errors'][0] > 1e-5:
                raise ValueError("the neutral reference must be a translation eigenstate")
            phases.append(result['matrix'][0, 0])
        matches = np.flatnonzero(
            np.all(np.isclose(np.exp(-2j * np.pi * scaled_kpts), phases,
                              atol=1e-8, rtol=0), axis=1))
        if len(matches) != 1:
            raise ValueError("could not assign a unique neutral reference momentum")
        return matches[0]

    def _product_contraction(self, ci, nelec_frs, states):
        """Return the function giving (H, S) of two products.

        ci is indexed [fragment][product]; states maps a product to its basis state.
        """
        ecore, h1, h2 = ham_2q(self._las)
        return _product_matrix_elements(
            h1, h2, ci, self._las.ncas_sub, nelec_frs, ecore)[0]

    def _matrix_elements(self, basis):
        products = [component for state in basis for component in state]
        ci, counts, weights = zip(*products)
        contract = self._product_contraction(
            list(zip(*ci)), np.stack(counts, axis=1),
            np.repeat(np.arange(len(basis)), [len(state) for state in basis]))
        offsets = np.cumsum([0] + [len(state) for state in basis])

        def matrix_element(bra, ket):
            value = np.zeros(2, dtype=complex)
            for i in range(offsets[bra], offsets[bra + 1]):
                for j in range(offsets[ket], offsets[ket + 1]):
                    value += np.conj(weights[i]) * weights[j] * np.asarray(contract(i, j))
            return value

        return matrix_element

    def _solve_momentum_blocks(self, matrix_element, reference_k):
        ncell = self._lattice.ncell
        nchannels = len(self.directions)
        # Rows between a cell-zero CT state and each translated CT ket.
        rows = np.empty((nchannels, nchannels, ncell, 2), dtype=complex)
        for bra, ket, cell in np.ndindex(rows.shape[:3]):
            rows[bra, ket, cell] = matrix_element(1 + bra * ncell, 1 + ket * ncell + cell)
        neutral = matrix_element(0, 0)
        coupling = np.asarray([matrix_element(0, 1 + ket * ncell)
                               for ket in range(nchannels)]).reshape(nchannels, 2)
        coupling *= np.sqrt(ncell)
        scaled_kpts = self._las.cell.get_scaled_kpts(self._las.kpts)
        results = []
        for index, scaled_k in enumerate(scaled_kpts):
            bloch = np.exp(2j * np.pi * (self._lattice.R_indices @ scaled_k))
            matrices = np.einsum('abrv,r->vab', rows, bloch)
            if index == reference_k:
                augmented = np.empty((2, nchannels + 1, nchannels + 1), dtype=complex)
                augmented[:, 0, 0] = neutral
                augmented[:, 0, 1:] = coupling.T
                augmented[:, 1:, 0] = coupling.T.conj()
                augmented[:, 1:, 1:] = matrices
                matrices = augmented
            ham, ovlp = matrices
            energies, si = diagonalize(ham, ovlp)
            results.append(dict(target_k=index, scaled_k=scaled_k, ham=ham, ovlp=ovlp,
                                si=si, e_tot_supercell=energies, e_tot=energies / ncell))
        return results

    def kernel(self):
        self._clear_results()
        las = self._las
        if las.nroots != 1 or las.ci is None or not las.converged:
            raise ValueError("supply a converged single-root neutral LAS reference")
        counts = las.get_nelec_frs()[:, 0]
        if (np.any(counts != las.nelecas) or np.any(counts[:, 0] != counts[:, 1])
                or np.any(counts[:, 1] < 1) or np.any(counts[:, 1] >= las.ncas_sub)
                or any(box.fcisolvers[0].smult != 1 for box in las.fciboxes)
                or np.any(las.ncas_sub != las.ncas)):
            raise ValueError("CT kLASSI requires identical singlet fragments with occupied "
                             "and unoccupied active spin orbitals")
        neutral = ([row[0] for row in las.ci], counts, 1.)
        basis = [[neutral]]
        states = []
        if self.trans_symm:
            lattice, orbitals = klassi_trans.prepare_orbital_translation(las, las.mo_coeff)
            translations = [klassi_trans.orbital_translation_from_wannier(
                lattice, orbitals, shift) for shift in lattice.R_indices]
            generators = [translations[lattice.R_to_i[lattice.mod_index(axis)]]
                          for axis in np.eye(3, dtype=int)]
            reference_k = self._neutral_momentum(neutral, generators)
            for hole, particle in self.pairs[::lattice.ncell]:
                state = self._solve_pair(hole, particle)
                states.append(state)
                components = self._singlet_components(state, hole, particle)
                basis.extend(self._translate_components(components, *shift)
                             for shift in translations)
            self.k_results = self._solve_momentum_blocks(
                self._matrix_elements(basis), reference_k)
            energies = np.sort(np.concatenate([r['e_tot_supercell'] for r in self.k_results]))
        else:
            for hole, particle in self.pairs:
                state = self._solve_pair(hole, particle)
                states.append(state)
                basis.append(self._singlet_components(state, hole, particle))
            ham, ovlp = _build_full_matrices(self._matrix_elements(basis), len(basis),
                                              self.verbose >= lib.logger.DEBUG)
            energies, self.si = diagonalize(ham, ovlp)
            self.ham, self.ovlp = ham, ovlp
        self.ct_states = states
        self.e_tot_supercell = energies
        self.e_tot = energies / self._lattice.ncell
        self.converged = True
        return self.e_tot
