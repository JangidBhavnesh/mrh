"""Fixed-orbital periodic LAS state interaction without translation adaptation.

Product states use fragment-major fermion ordering: alpha then beta orbitals
within each fragment. Integrals use the spatial-orbital chemists' convention.
Matrix elements are contracted from local transition tensors, without expanding
the product states into the full-supercell determinant space.
"""

from itertools import product

import numpy as np
from scipy import linalg
from pyscf import lib
from pyscf.fci import addons, cistring

from mrh.my_pyscf.pbc.mcscf.klasci import PBCLASCINoSymm, kLASCI
from mrh.my_pyscf.pbc.mcscf import klassi_trans


def _apply_local(ci, norb, nelec, spin, create, orbital):
    """Apply a local fermion operator, retaining complex CI coefficients."""
    operation = ((addons.des_a, addons.des_b),
                 (addons.cre_a, addons.cre_b))[create][spin]
    return (operation(ci.real, norb, nelec, orbital)
            + 1j * operation(ci.imag, norb, nelec, orbital))


def _apply_local_operator_strings(ci, norb, nelec, operators):
    """Apply operators in action order, keeping one CI vector per orbital tuple."""
    nelec = nelec.copy()
    vectors = np.asarray(ci).reshape(1, *ci.shape)
    for spin, create in operators:
        if (create and nelec[spin] == norb) or (not create and nelec[spin] == 0):
            return None
        counts = tuple(nelec)
        vectors = np.stack([
            _apply_local(vector, norb, counts, spin, create, orbital)
            for vector in vectors
            for orbital in range(norb)
        ])
        nelec[spin] += 1 if create else -1
    return vectors.reshape(len(vectors), -1)


class _ProductTransition:
    """Cache fragment transition tensors for one bra/ket product pair."""

    def __init__(self, bra, ket, norb, nelec_bra, nelec_ket):
        self.bra, self.ket = bra, ket
        self.norb = norb
        self.nelec_bra = np.asarray(nelec_bra)
        self.nelec_ket = np.asarray(nelec_ket)
        self.cache = {}

    def local_tensor(self, frag, operators):
        key = (frag, tuple(operators))
        if key in self.cache:
            return self.cache[key]
        norb = self.norb[frag]
        nops = len(operators)
        split = nops // 2
        # Meet in the middle: apply the adjoint of the left operator string
        # to the bra and the right string to the ket. Each vector is reused
        # for every orbital combination on the opposite side.
        bra_ops = tuple((spin, not create) for spin, create in operators[:split])
        ket_ops = tuple(reversed(operators[split:]))
        left = _apply_local_operator_strings(self.bra[frag], norb, self.nelec_bra[frag], bra_ops)
        right = _apply_local_operator_strings(self.ket[frag], norb, self.nelec_ket[frag], ket_ops)
        if left is None or right is None:
            tensor = np.zeros((norb,) * nops, dtype=complex)
        else:
            axes = (*range(split), *range(nops - 1, split - 1, -1))
            tensor = (left.conj() @ right.T).reshape((norb,) * nops).transpose(axes)
        self.cache[key] = tensor
        return tensor

    def contract(self, integrals, operators):
        """Contract operator blocks, or return a transition block if integrals is None."""
        # Each operator carries (fragment, spin, creation, output axis).
        nelec = self.nelec_ket.copy()
        sign = 1
        # Jordan-Wigner parity follows the occupations at each operator action.
        for frag, spin, create, _ in reversed(operators):
            if (create and nelec[frag, spin] == self.norb[frag]
                    or not create and nelec[frag, spin] == 0):
                return 0j
            if nelec[:frag].sum() % 2:
                sign = -sign
            nelec[frag, spin] += 1 if create else -1
        if not np.array_equal(nelec, self.nelec_bra):
            return 0j
        if integrals is None:
            args = []
            output = list(range(len(operators)))
        else:
            args = [integrals, list(range(integrals.ndim))]
            output = []
        for frag in range(len(self.norb)):
            local = [(spin, create) for f, spin, create, _ in operators if f == frag]
            labels = [label for f, _, _, label in operators if f == frag]
            args.extend((self.local_tensor(frag, local), labels))
        return sign * np.einsum(*args, output, optimize=True)


def ham_2q(las, mo_coeff=None):
    """Return (ecore, h1, h2) in the full-supercell Wannier active space."""
    if mo_coeff is None:
        mo_coeff = las.mo_coeff
    h1, ecore = las.h1e_for_cas(mo_coeff=mo_coeff)
    return ecore, h1, las.get_h2cas(mo_coeff)


def make_charged_states(las, charge, mo_coeff=None, charged_spin=None,
                        charged_spin_mult=None, *, trans_symm=False):
    """Independently solve one charged LAS reference for each Wannier cell.

    las supplies the neutral partition, common orbitals, and CI convergence
    settings. Every solved reference optimizes all its fragment CI vectors.
    With trans_symm=True only the cell-zero reference is solved and returned.
    Its translated products are available through get_translated_states().
    Currently supports one root and identical neutral fragment quantum numbers.
    """
    if not isinstance(charge, (int, np.integer)) or charge not in (-1, 1):
        raise ValueError("charged kLASSI requires charge +1 or -1")
    if getattr(las, 'charge', 0) or las.nroots != 1:
        raise ValueError("supply a neutral, single-root LAS reference")
    nelec = las.get_nelec_frs()[:, 0]
    smults = [box.fcisolvers[0].smult for box in las.fciboxes]
    if (np.any(las.ncas_sub != las.ncas) or np.any(nelec != las.nelecas)
            or any(s != smults[0] for s in smults)):
        raise ValueError("neutral fragments must have identical orbital, electron, and spin sectors")
    if mo_coeff is None:
        mo_coeff = las.mo_coeff
    mo_coeff = np.asarray(mo_coeff)
    if (mo_coeff.ndim != 3 or mo_coeff.shape[0] != las.nkpts
            or mo_coeff.shape[1] != las.cell.nao_nr()
            or mo_coeff.shape[2] < las.ncore + las.ncas):
        raise ValueError("mo_coeff must contain common k-point core and active orbitals")
    states = []
    for ref_cell in range(1 if trans_symm else las.nfrags):
        options = {'trans_symm': True} if trans_symm else {}
        state = kLASCI(las._scf, las.ncas, las.nelecas, ncore=las.ncore,
                       spin_mult=smults[0], kmesh=las.kmesh, charge=charge,
                       ref_cell=ref_cell, charged_spin=charged_spin,
                       charged_spin_mult=charged_spin_mult, **options)
        for attr in ('verbose', 'stdout', 'max_memory', 'conv_tol_grad',
                     'conv_tol_self', 'max_cycle_macro'):
            setattr(state, attr, getattr(las, attr))
        lib.logger.info(las, "Solving charge %+d on cell %d", charge, ref_cell)
        state.kernel(mo_coeff.copy())
        if not state.converged:
            raise RuntimeError(f"charged LASCI did not converge on reference cell {ref_cell}")
        states.append(state)
    return states


def build_hamiltonian(h1, h2, ci, ncas_sub, nelec_frs, ecore=0, *,
                      verbose=lib.logger.WARN, _translation_mesh=None):
    """Build complex H and S from single-root LAS product states.

    ci[fragment][state] contains a determinant-basis fragment CI matrix;
    nelec_frs has shape (nfrags, nstates, 2). All states must have the same
    total alpha and beta counts and use the same orthonormal orbital set.
    H includes ecore*S and is in full-supercell energy units.

    The integrals and core energy must define a Hermitian operator. Only one
    triangle is contracted unless DEBUG verbosity enables independent checks
    of the reflected elements and the imaginary parts of the diagonal.
    """
    matrix_element, nstates = _product_matrix_elements(h1, h2, ci, ncas_sub, nelec_frs, ecore)
    debug = verbose >= lib.logger.DEBUG
    if _translation_mesh is not None:
        return _build_translated_matrices(matrix_element, _translation_mesh, nstates, debug)
    return _build_full_matrices(matrix_element, nstates, debug)


def _product_matrix_elements(h1, h2, ci, ncas_sub, nelec_frs, ecore):
    ncas_sub = np.asarray(ncas_sub, dtype=int)
    nelec_frs = np.asarray(nelec_frs)
    if (nelec_frs.ndim != 3 or nelec_frs.shape[0] != len(ncas_sub)
            or nelec_frs.shape[2] != 2 or nelec_frs.shape[1] == 0
            or not np.issubdtype(nelec_frs.dtype, np.integer)):
        raise ValueError("nelec_frs must have shape (nfrags, nstates, 2) with integer counts")
    nfrags, nstates = nelec_frs.shape[:2]
    if (np.any(ncas_sub <= 0) or np.any(nelec_frs < 0)
            or np.any(nelec_frs > ncas_sub[:, None, None])):
        raise ValueError("invalid fragment orbital or electron counts")
    totals = nelec_frs.sum(axis=0)
    if np.any(totals != totals[0]):
        raise ValueError("all LAS states must have the same total alpha and beta counts")
    norb = int(ncas_sub.sum())
    h1, h2 = np.asarray(h1), np.asarray(h2)
    if h1.shape != (norb, norb) or h2.shape != (norb,) * 4:
        raise ValueError("integral dimensions do not match the full active space")
    if len(ci) != nfrags or any(len(row) != nstates for row in ci):
        raise ValueError("ci must contain one vector per fragment and state")
    ci = [[np.asarray(c, dtype=complex) for c in row] for row in ci]
    for frag, row in enumerate(ci):
        for state, c in enumerate(row):
            shape = tuple(cistring.num_strings(ncas_sub[frag], n)
                          for n in nelec_frs[frag, state])
            if c.shape != shape or not np.all(np.isfinite(c)):
                raise ValueError("fragment CI shape or values are invalid")
    offsets = np.concatenate(([0], np.cumsum(ncas_sub)))
    slices = [slice(i, j) for i, j in zip(offsets[:-1], offsets[1:])]

    def matrix_element(bra, ket):
        transition = _ProductTransition(
            [row[bra] for row in ci], [row[ket] for row in ci], ncas_sub,
            nelec_frs[:, bra], nelec_frs[:, ket])
        overlap = transition.contract(np.asarray(1.), [])
        value = 0j
        for p, q in product(range(nfrags), repeat=2):
            block = h1[slices[p], slices[q]]
            for spin in range(2):
                value += transition.contract(
                    block, [(p, spin, True, 0), (q, spin, False, 1)])
        for p, q, r, s in product(range(nfrags), repeat=4):
            block = h2[slices[p], slices[q], slices[r], slices[s]]
            for sigma, tau in product(range(2), repeat=2):
                value += .5 * transition.contract(block, [
                    (p, sigma, True, 0), (r, tau, True, 2),
                    (s, tau, False, 3), (q, sigma, False, 1)])
        return value + ecore * overlap, overlap

    return matrix_element, nstates


def _build_full_matrices(matrix_element, nstates, debug):
    ham = np.zeros((nstates, nstates), dtype=complex)
    ovlp = np.zeros_like(ham)
    for bra in range(nstates):
        for ket in range(bra + 1):
            value, overlap = matrix_element(bra, ket)
            if bra == ket:
                if debug and not np.allclose(
                        [value.imag, overlap.imag], 0, atol=5e-10, rtol=0):
                    raise ValueError(
                        f"Nonreal LASSI diagonal at state {bra}: "
                        f"Im(H)={value.imag:.3g}, Im(S)={overlap.imag:.3g}")
                ham[bra, bra], ovlp[bra, bra] = value.real, overlap.real
                continue
            if debug:
                reverse_value, reverse_overlap = matrix_element(ket, bra)
                if not np.allclose([reverse_value, reverse_overlap],
                                   [value.conjugate(), overlap.conjugate()],
                                   atol=1e-9, rtol=1e-10):
                    raise ValueError(
                        f"Non-Hermitian LASSI elements for states {bra}, {ket}: "
                        f"|ΔH|={abs(reverse_value - value.conjugate()):.3g}, "
                        f"|ΔS|={abs(reverse_overlap - overlap.conjugate()):.3g}")
            ham[bra, ket], ovlp[bra, ket] = value, overlap
            ham[ket, bra], ovlp[ket, bra] = value.conjugate(), overlap.conjugate()
    return ham, ovlp


def _build_translated_matrices(matrix_element, kmesh, nstates, debug):
    """Build H and S in the gauge |R> = T_R|0> on an unshifted mesh."""
    if np.prod(kmesh) != nstates:
        raise ValueError("translation matrix build requires one state per mesh cell")
    cells = np.array(list(np.ndindex(tuple(kmesh))))
    inverse = np.ravel_multi_index(np.mod(-cells, kmesh).T, kmesh)
    row = np.empty((nstates, 2), dtype=complex)
    for ket, reverse in enumerate(inverse):
        if ket > reverse:
            continue
        value = np.asarray(matrix_element(0, ket))
        if ket == reverse:
            row[ket] = value.real
        else:
            row[ket], row[reverse] = value, value.conj()

    # Simultaneous translation of bra and ket preserves H and S.
    relative = np.mod(cells[None, :, :] - cells[:, None, :], kmesh)
    indices = np.ravel_multi_index(np.moveaxis(relative, -1, 0), kmesh)
    ham, ovlp = row[indices].transpose(2, 0, 1).copy()
    if debug:
        for bra, ket in np.ndindex(nstates, nstates):
            expected = matrix_element(bra, ket)
            actual = (ham[bra, ket], ovlp[bra, ket])
            if not np.allclose(expected, actual, atol=1e-8, rtol=0):
                dh, ds = np.abs(np.subtract(expected, actual))
                raise ValueError(
                    f"Translated kLASSI matrix mismatch at ({bra}, {ket}): "
                    f"|ΔH|={dh:.3g}, |ΔS|={ds:.3g}")
    return ham, ovlp


def diagonalize(ham, ovlp):
    """Solve H C = S C E, rejecting invalid or linearly dependent bases."""
    ham, ovlp = np.asarray(ham), np.asarray(ovlp)
    if (ham.ndim != 2 or ham.shape[0] != ham.shape[1]
            or ovlp.shape != ham.shape or not ham.size):
        raise ValueError("H and S must be nonempty square matrices of equal shape")
    for name, matrix in (('Hamiltonian', ham), ('overlap', ovlp)):
        if (not np.all(np.isfinite(matrix))
                or not np.allclose(matrix, matrix.conj().T, atol=1e-9, rtol=1e-10)):
            raise ValueError(f"{name} must be finite and Hermitian")
    if np.min(linalg.eigvalsh(ovlp)) <= 1e-10:
        raise ValueError("LAS overlap is not positive definite; remove dependent states")
    return linalg.eigh(ham, ovlp)


def diagonalize_momentum(ham, ovlp, translations, kmesh, scaled_kpts,
                         tol=1e-5, energy_tol=1e-7):
    """Solve H_K C_K = S_K C_K E_K in every total-momentum sector.

    Each returned dict contains target_k (input k-point index), scaled_k,
    basis U_K, ham = U_K^dagger H U_K, ovlp = U_K^dagger S U_K,
    e_tot_supercell, and si (eigenvectors in the original product basis).
    Empty sectors are retained. energy_tol is absolute Ha per supercell.
    Off-block couplings and the combined spectrum are checked against H;
    a nonsymmetric Hamiltonian is never silently averaged or truncated.
    """
    if not np.isfinite(energy_tol) or energy_tol <= 0:
        raise ValueError("energy_tol must be finite and positive")
    full_energies, _ = diagonalize(ham, ovlp)
    ham, ovlp = np.asarray(ham), np.asarray(ovlp)
    bases = klassi_trans.momentum_basis(translations, ovlp, kmesh, scaled_kpts, tol)
    results = []
    for target_k, (k, basis) in enumerate(zip(scaled_kpts, bases)):
        hk = basis.conj().T @ ham @ basis
        sk = basis.conj().T @ ovlp @ basis
        if basis.shape[1]:
            energies, vectors = diagonalize(hk, sk)
        else:
            energies, vectors = np.empty(0), np.empty((0, 0), dtype=complex)
        results.append(dict(target_k=target_k, scaled_k=np.array(k, copy=True),
                            basis=basis, ham=hk, ovlp=sk,
                            e_tot_supercell=energies, si=basis @ vectors))
    combined = np.concatenate(bases, axis=1)
    blocked = linalg.block_diag(*(r['ham'] for r in results))
    if np.max(abs(combined.conj().T @ ham @ combined - blocked)) > energy_tol:
        raise ValueError("Hamiltonian couples distinct momentum sectors above energy_tol")
    energies = np.sort(np.concatenate([r['e_tot_supercell'] for r in results]))
    if not np.allclose(energies, full_energies, atol=energy_tol, rtol=0):
        raise ValueError("momentum-block spectrum does not reproduce the full LASSI spectrum")
    return results


class KLASSI(lib.StreamObject):
    """Charged periodic LAS state interaction in common, fixed orbitals.

    Args:
        las: Neutral reference defining the charged solves, or a converged
            charged kLASCI or kLASSCF reference to translate directly.
        charge: +1 (one hole) or -1 (one added electron) across the full mesh.
            Defaults to +1 for a neutral reference or the charge of a charged one.
        charged_spin: N_alpha - N_beta on the charged fragment; defaults as
            in KLASCI. This is not the total supercell spin projection.
        charged_spin_mult: Charged-fragment 2S+1, as in KLASCI.
        trans_symm: Build H/S by translating one charged product. This is
            the default for charged references. DEBUG contracts every element.

    For a neutral reference with trans_symm=False, kernel() solves one product per cell,
    then diagonalizes their full state-interaction matrix. kernel_kpts()
    subsequently checks translation symmetry and solves total-momentum blocks.
    A converged charged kLASCI or kLASSCF reference supplies the orbitals
    and CI directly. Its product is translated to every cell in the same
    orbital basis.

    One local root per fragment and one charged channel are supported.

    Results:
        charged_states: Independently solved KLASCI objects in reference-cell
            order. With trans_symm=True this contains one reference solver;
            ci and nelec_frs still include every translated product.
        ci, nelec_frs: Fragment CI vectors and counts, indexed [fragment][state].
        ham, ovlp: Full-supercell Hamiltonian and overlap in the product basis.
        e_tot: Sorted state-interaction energies per primitive cell.
        e_tot_supercell: The corresponding full-supercell energies.
        si: Eigenvectors in columns; si.conj().T @ ovlp @ si is the identity.
        s2, spin_multiplicity: Root <S^2> and sqrt(1 + 4<S^2>). The latter
            is an effective 2S+1 for states that are not eigenstates of S^2.
        k_results: Per-momentum result dictionaries from kernel_kpts(), in the
            original k-point order; None until momentum blocks are solved.

    The contraction backend avoids full-supercell CI vectors but visits all
    two-electron fragment blocks. Large meshes will need a more efficient
    screened backend. Momentum blocking currently follows full H/S construction.
    """

    _keys = {'trans_symm', 'charge', 'charged_spin', 'charged_spin_mult', 'mo_coeff',
             'ncas_sub', 'nkpts', 'ref_cells', 'charged_states', 'ci',
             'nelec_frs', 'ham', 'ovlp', 'e_tot', 'e_tot_supercell', 'si',
             's2', 'spin_multiplicity', 'k_results', 'converged'}

    def __init__(self, las, charge=None, charged_spin=None, charged_spin_mult=None,
                 *, trans_symm=None):
        if not isinstance(las, PBCLASCINoSymm):
            raise TypeError("KLASSI requires a kLASCI or kLASSCF object")
        reference_charge = getattr(las, 'charge', 0)
        if charge is None:
            charge = reference_charge or 1
        if not isinstance(charge, (int, np.integer)) or charge not in (-1, 1):
            raise ValueError("charged kLASSI requires charge +1 or -1")
        if trans_symm is None:
            trans_symm = bool(reference_charge)
        if not isinstance(trans_symm, (bool, np.bool_)):
            raise TypeError("trans_symm must be a boolean")
        if reference_charge:
            if not trans_symm:
                raise ValueError("a charged LAS reference requires trans_symm=True")
            if charge != reference_charge:
                raise ValueError("charge must match the charged LAS reference")
            if ((charged_spin is not None and charged_spin != las.charged_spin)
                    or (charged_spin_mult is not None
                        and charged_spin_mult != las.charged_spin_mult)):
                raise ValueError("charged spin must match the charged LAS reference")
            charged_spin = las.charged_spin
            charged_spin_mult = las.charged_spin_mult
        self.trans_symm = bool(trans_symm)
        self._las = las
        self._use_charged_reference = bool(reference_charge)
        self.charge = int(charge)
        self.charged_spin = charged_spin
        self.charged_spin_mult = charged_spin_mult
        self.verbose, self.stdout, self.max_memory = las.verbose, las.stdout, las.max_memory
        self.mo_coeff = np.array(las.mo_coeff, copy=True)
        self.ncas_sub = las.ncas_sub.copy()
        self.nkpts = las.nkpts
        self.ref_cells = np.arange(las.nfrags)
        self.charged_states = []
        self.ci = self.nelec_frs = None
        self.ham = self.ovlp = self.si = None
        self.e_tot = self.e_tot_supercell = None
        self.s2 = self.spin_multiplicity = None
        self.k_results = None
        self.converged = False

    def kernel(self, mo_coeff=None):
        """Return (energies per cell, SI coefficients) for one charge sector."""
        self.converged = False
        self.charged_states = []
        self.ci = self.nelec_frs = None
        self.ham = self.ovlp = self.si = None
        self.e_tot = self.e_tot_supercell = None
        self.s2 = self.spin_multiplicity = None
        self.k_results = None
        if self._use_charged_reference:
            reference = self._las
            if (reference.charge, reference.charged_spin, reference.charged_spin_mult) != (
                    self.charge, self.charged_spin, self.charged_spin_mult):
                raise ValueError("the charged LAS sector changed after constructing kLASSI")
            if mo_coeff is not None and not np.array_equal(mo_coeff, reference.mo_coeff):
                raise ValueError("orbitals must match the optimized charged LAS reference")
            self.mo_coeff = np.array(reference.mo_coeff, copy=True)
            self.charged_states = [reference]
        else:
            if mo_coeff is not None:
                self.mo_coeff = np.array(mo_coeff, copy=True)
            self.charged_states = make_charged_states(
                self._las, self.charge, mo_coeff=self.mo_coeff,
                charged_spin=self.charged_spin, charged_spin_mult=self.charged_spin_mult,
                trans_symm=self.trans_symm)
        if self.trans_symm:
            states = self.charged_states[0].get_translated_states(copy=False)
            self.ci = [list(row) for row in zip(*(state.ci for state in states))]
            self.nelec_frs = np.stack([state.nelec for state in states], axis=1)
        else:
            self.ci = [[state.ci[f][0] for state in self.charged_states]
                       for f in range(len(self.ncas_sub))]
            self.nelec_frs = np.stack(
                [state.get_nelec_frs()[:, 0] for state in self.charged_states], axis=1)
        ecore, h1, h2 = ham_2q(self._las, self.mo_coeff)
        self.ham, self.ovlp = build_hamiltonian(
            h1, h2, self.ci, self.ncas_sub, self.nelec_frs, ecore, verbose=self.verbose,
            _translation_mesh=self._las.kmesh if self.trans_symm else None)
        reference_energies = np.asarray([s.e_tot for s in self.charged_states]) * self.nkpts
        if not np.allclose(np.diag(self.ham), reference_energies, atol=1e-8, rtol=1e-10):
            raise RuntimeError("LASSI diagonal does not reproduce the charged LAS energies")
        self.e_tot_supercell, self.si = diagonalize(self.ham, self.ovlp)
        self.e_tot = self.e_tot_supercell / self.nkpts
        self.s2, self.spin_multiplicity = self.spin_square()
        self.converged = True
        self._finalize()
        return self.e_tot, self.si

    def _rdm_coefficients(self, state, si):
        if not self.converged:
            raise RuntimeError("run kLASSI before computing reduced density matrices")
        if not isinstance(state, (int, np.integer)):
            raise TypeError("state must be an integer column index")
        si = np.asarray(self.si if si is None else si)
        if si.ndim == 1:
            si = si[:, None]
        if si.ndim != 2 or si.shape[0] != self.ovlp.shape[0]:
            raise ValueError("si must have one row per LAS product")
        if not -si.shape[1] <= state < si.shape[1]:
            raise IndexError("RDM state index is out of range")
        coeff = si[:, state]
        norm = np.vdot(coeff, self.ovlp @ coeff).real
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("RDM state must have a finite positive norm")
        return coeff / np.sqrt(norm)

    def _make_active_rdm(self, order, state, si, spin_resolved):
        coeff = self._rdm_coefficients(state, si)
        nfrags = len(self.ncas_sub)
        offsets = np.r_[0, np.cumsum(self.ncas_sub)]
        slices = [slice(start, stop) for start, stop in zip(offsets[:-1], offsets[1:])]
        spin_shape = (2,) * order if spin_resolved else ()
        density = np.zeros(spin_shape + (offsets[-1],) * (2 * order), dtype=complex)
        active = np.flatnonzero(coeff)
        changes = {
            (bra, ket): tuple((self.nelec_frs[:, bra] - self.nelec_frs[:, ket]).ravel())
            for bra, ket in product(active, repeat=2)
        }
        # Every transition with the same change in fragment occupations has the
        # same candidate operator blocks. Screen these once for the entire root.
        blocks_by_change = {change: [] for change in changes.values()}
        for fragments in product(range(nfrags), repeat=2 * order):
            orbitals = tuple(slices[f] for f in fragments)
            for spins in product(range(2), repeat=order):
                change = [0] * (2 * nfrags)
                for i, spin in enumerate(spins):
                    change[2 * fragments[2*i] + spin] += 1
                    change[2 * fragments[2*i+1] + spin] -= 1
                candidates = blocks_by_change.get(tuple(change))
                if candidates is None:
                    continue
                creators = [(fragments[2*i], spin, True, 2*i)
                            for i, spin in enumerate(spins)]
                annihilators = [(fragments[2*i+1], spins[i], False, 2*i+1)
                                for i in reversed(range(order))]
                index = (spins if spin_resolved else ()) + orbitals
                candidates.append((index, creators + annihilators))
        for (bra, ket), change in changes.items():
            weight = coeff[bra].conjugate() * coeff[ket]
            transition = _ProductTransition(
                [row[bra] for row in self.ci], [row[ket] for row in self.ci],
                self.ncas_sub, self.nelec_frs[:, bra], self.nelec_frs[:, ket])
            for index, operators in blocks_by_change[change]:
                block = transition.contract(None, operators)
                if not np.isscalar(block):
                    density[index] += weight * block
        return density

    def make_rdm1s(self, state=0, si=None):
        """Return spin-resolved active 1-RDMs in full-supercell Wannier orbitals.

        The shape is (2, norb, norb) with D[s,p,q] = <q†_s p_s>.
        Select a full-space root by state, or pass the SI matrix from a
        momentum block and select a column within it. A single SI vector
        is also accepted. The state is normalized in the LAS overlap metric.
        """
        return self._make_active_rdm(1, state, si, True).swapaxes(-1, -2)

    def make_rdm1(self, state=0, si=None):
        """Return the spin-summed active 1-RDM; see make_rdm1s."""
        return self.make_rdm1s(state=state, si=si).sum(axis=0)

    make_casdm1s = make_rdm1s
    make_casdm1 = make_rdm1

    def make_rdm2s(self, state=0, si=None):
        """Return active 2-RDM spin blocks in full-supercell Wannier orbitals.

        Axes are (spin, p, q, spin, r, s), as in molecular LASSI.
        Each element is <p†_sigma r†_tau s_tau q_sigma>.
        State and SI selection follow make_rdm1s.
        """
        return self._make_active_rdm(2, state, si, True).transpose(0, 2, 3, 1, 4, 5)

    def make_rdm2(self, state=0, si=None):
        """Return the spin-summed active 2-RDM in (p, q, r, s) ordering."""
        return self._make_active_rdm(2, state, si, False)

    def make_rdm12s(self, state=0, si=None):
        """Return spin-resolved active 1- and 2-RDMs for the selected state."""
        return self.make_rdm1s(state, si), self.make_rdm2s(state, si)

    def make_rdm12(self, state=0, si=None):
        """Return spin-summed active 1- and 2-RDMs for the selected state."""
        return self.make_rdm1(state, si), self.make_rdm2(state, si)

    make_casdm2s = make_rdm2s
    make_casdm2 = make_rdm2
    make_casdm12s = make_rdm12s
    make_casdm12 = make_rdm12

    def spin_square(self, si=None):
        """Return total <S^2> and effective multiplicity for each SI column.

        Defaults to the full-space roots; optional si uses the same LAS basis.
        S^2 preserves every fragment's electron count, so its matrix is
        diagonal in this one-charged-state-per-cell basis. Each product has
        <S^2> = sum_f S_f(S_f+1) + 2 sum_{f<g} M_f M_g.
        """
        if si is None:
            si = self.si
        if si is None:
            raise ValueError("run kLASSI before evaluating the root spins")
        smults = np.array([[box.fcisolvers[0].smult for box in state.fciboxes]
                           for state in self.charged_states])
        ms = (self.nelec_frs[:, :, 0] - self.nelec_frs[:, :, 1]).T / 2
        # Translating permutes local multiplicities and preserves their sum.
        local_s2 = ((smults ** 2 - 1) / 4).sum(axis=1)
        product_s2 = local_s2 + ms.sum(axis=1) ** 2 - (ms ** 2).sum(axis=1)
        weights = abs(si) ** 2 * self.ovlp.diagonal().real[:, None]
        s2 = product_s2 @ weights / weights.sum(axis=0)
        return s2, np.sqrt(1 + 4 * s2)

    def get_translation_matrix(self, translation, tol=1e-5, energy_tol=1e-7,
                               orbital_tol=1e-8):
        """Return a validated many-electron translation in lattice units.

        Example: get_translation_matrix((1, 0, 0)) translates one cell along
        the first lattice vector. This checks basis closure, H/S invariance,
        and the finite translation-group cycle. It does not assign momenta.
        """
        return klassi_trans.check_translation(
            self, translation, tol, energy_tol, orbital_tol)['matrix']

    def check_translation_symmetry(self, tol=1e-5, energy_tol=1e-7, orbital_tol=1e-8):
        """Return generator matrices and errors after checking all translations.

        Each lattice-generator key maps to matrix, overlap, closure_errors,
        overlap_error, hamiltonian_error, and group_error. energy_tol is in
        Hartree per supercell; the other error thresholds are dimensionless.
        The independent references and state-interaction results are unchanged.
        """
        return klassi_trans.check_translation_symmetry(self, tol, energy_tol, orbital_tol)

    def kernel_kpts(self, tol=1e-5, energy_tol=1e-7, orbital_tol=1e-8):
        """Resolve an existing kernel() result into total-momentum sectors.

        Returns and stores k_results, a list in self._las.kpts order. Each
        dict contains target_k, kpt (Cartesian), scaled_k (reciprocal lattice),
        basis U_K, ham, ovlp, si (columns in the original LAS basis), e_tot
        (Ha/cell), e_tot_supercell, s2, spin_multiplicity, charge, and nkpts.
        Empty sectors have zero columns/roots. T_a has eigenvalue exp(-i K.a).

        K is total many-electron momentum, not the added electron or hole
        momentum; that conversion also requires the neutral reference's K.
        Requires a complete unshifted mesh and translation-closed references.
        Full-space results and independently optimized references are retained.
        energy_tol is Ha/supercell; other tolerances are dimensionless.
        """
        self.k_results = None
        checks = self.check_translation_symmetry(tol, energy_tol, orbital_tol)
        generators = [checks[tuple(t)]['matrix'] for t in np.eye(3, dtype=int)]
        kpts = np.asarray(self._las.kpts)
        scaled = self._las.cell.get_scaled_kpts(kpts)
        results = diagonalize_momentum(self.ham, self.ovlp, generators,
                                       self._las.kmesh, scaled, tol, energy_tol)
        for result, kpt in zip(results, kpts):
            result['kpt'] = kpt.copy()
            result['e_tot'] = result['e_tot_supercell'] / self.nkpts
            result['s2'], result['spin_multiplicity'] = self.spin_square(result['si'])
            result['charge'], result['nkpts'] = self.charge, self.nkpts
        self.k_results = results
        self._finalize_kpts()
        return results

    def _finalize_kpts(self):
        log = lib.logger.new_logger(self)
        active_space = f"({int(self.nelec_frs[:, 0].sum())}, {int(self.ncas_sub.sum())})"
        log.info("\nk-LASSI charge %+d: total many-electron momentum blocks", self.charge)
        log.debug("K is in reciprocal-lattice coordinates; T_a = exp(-i K.a).")
        log.info("%4s  %31s  %5s  %23s  %22s  %12s", "K id", "K (scaled)", "State",
                 "Total Active Space (e,o)", "Energies (Ha/cell)", "Spin (2S+1)")
        for result in self.k_results:
            klabel = "(% .6f, % .6f, % .6f)" % tuple(result['scaled_k'])
            for root, energy in enumerate(result['e_tot']):
                log.info("%4d  %31s  %5d  %23s  %22.12f  %12.6f",
                         result['target_k'], klabel, root, active_space,
                         energy, result['spin_multiplicity'][root])
        return self

    def _finalize(self):
        log = lib.logger.new_logger(self)
        # Use actual supercell counts: positive charge removes an electron.
        nelec = int(self.nelec_frs[:, 0].sum())
        active_space = f"({nelec}, {int(self.ncas_sub.sum())})"
        log.info("\nk-LASSI charge %+d", self.charge)
        log.info("%5s  %23s  %22s  %12s", "State", "Total Active Space (e,o)",
                 "Energies (Ha/cell)", "Spin (2S+1)")
        for root, energy in enumerate(self.e_tot):
            log.info("%5d  %23s  %22.12f  %12.6f", root, active_space,
                     energy, self.spin_multiplicity[root])
        return self


kLASSI = KLASSI
