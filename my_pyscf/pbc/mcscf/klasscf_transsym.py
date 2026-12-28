"""k-LASSCF with translation-symmetric storage (under development).

Every cell carries the same CI vector, so only reference-cell quantities are
needed and no (nkpts*ncas)**4 tensor should ever be formed. See
debug/pbc/klasscf_transsym_plan.md for the implementation steps.
"""

import numpy as np

from mrh.my_pyscf.pbc.mcscf.klasci import PBCLASCITransSymm
from mrh.my_pyscf.pbc.mcscf.klasscf import (
    KLASSCF_UnitaryGroupGenerators, PBCLASSCFNoSymm,
)
from mrh.my_pyscf.pbc.mcscf.mc_ao2mo_opt import (
    build_fragment_eris, build_summed_paaa,
)
from mrh.my_pyscf.pbc.util.checks import _check_shape

# Author: Bhavnesh Jangid


def _not_implemented(name):
    """Block an inherited method that would build full active-space tensors."""
    def method(self, *args, **kwargs):
        raise NotImplementedError(
            f"{name} is not implemented for translation-symmetric k-LASSCF"
        )
    method.__name__ = name
    return method


def fragment_cumulant(casdm1s, casdm2):
    """Spin-summed 2-RDM cumulant of one cell; it is zero between cells."""
    casdm1 = casdm1s.sum(axis=0)
    cascm2 = casdm2 - np.multiply.outer(casdm1, casdm1)
    for dm in casdm1s:
        cascm2 += np.multiply.outer(dm, dm).transpose(0, 3, 2, 1)
    return cascm2


def fragment_potential(casdm1s, h2frag):
    """Mean field of the active electrons of one cell, (2, ncas, ncas)."""
    coulomb = np.tensordot(casdm1s.sum(axis=0), h2frag, axes=((0, 1), (2, 3)))
    exchange = np.tensordot(casdm1s, h2frag, axes=((1, 2), (2, 1)))
    return coulomb - exchange


def generalized_fock(h1s, paaa, casdm1s, cascm2, ncore, include_core=True):
    """F(k) = sum_s h_s(k) D_s + paaa(k) * cumulant / nk, in Bloch MOs.

    casdm1s and cascm2 belong to one cell, paaa comes from build_summed_paaa.
    Only the core and active columns are nonzero.
    """
    nkpts, ncas = h1s.shape[1], casdm1s.shape[1]
    core, active = slice(ncore), slice(ncore, ncore + ncas)
    fock = np.zeros(h1s.shape[1:], dtype=complex)
    if include_core:
        fock[:, :, core] = h1s[:, :, :, core].sum(axis=0)
    # casdm1s is <p^+ q>; F = h D uses the density <q^+ p>.
    fock[:, :, active] = np.einsum("skpq,srq->kpr", h1s[:, :, :, active], casdm1s)
    fock[:, :, active] += np.tensordot(
        paaa, cascm2, axes=((2, 3, 4), (1, 2, 3))) / nkpts
    return fock


class TransSymmActiveRotationMap:
    """Real coordinates of the active rotations that mix different cells.

    A k-diagonal kappa is translation symmetric, and its block inside one cell
    is the average of kappa(k) over k. That block is redundant with the CI
    vectors, so it is removed with an orthonormal real basis whose nk-1
    vectors sum to zero over k:

        kappa(k) = sum_m basis[k,m] X_m,  X_m anti-Hermitian (ncas**2 reals)

    This spans the same space as ActiveActiveRotationMap, without its
    (nk*ncas)**2 pair map and SVD. unpack is an isometry (Frobenius norm) and
    pack is both its adjoint and the projection onto this space.
    """

    def __init__(self, nkpts, ncas):
        self.nkpts, self.ncas = nkpts, ncas
        # Helmert basis: column m averages k <= m against k = m+1.
        self.basis = np.zeros((nkpts, nkpts - 1))
        for m in range(nkpts - 1):
            self.basis[:m+1, m] = 1.0
            self.basis[m+1, m] = -(m + 1.0)
            self.basis[:, m] /= np.sqrt((m + 1.0) * (m + 2.0))
        self._lower = np.tril_indices(ncas, -1)

    @property
    def nvar(self):
        """Number of independent real coordinates."""
        return (self.nkpts - 1) * self.ncas**2

    def pack(self, kappa_active):
        kappa = np.asarray(kappa_active)
        _check_shape(kappa, (self.nkpts, self.ncas, self.ncas), label="kappa_active")
        x = np.tensordot(self.basis, kappa, axes=(0, 0))
        x = (x - x.conj().transpose(0, 2, 1)) / 2.0
        a, b = self._lower
        lower = np.sqrt(2.0) * x[:, a, b]
        diagonal = np.einsum("maa->ma", x).imag
        return np.concatenate(
            (diagonal, lower.real, lower.imag), axis=1).ravel().astype(complex)

    def unpack(self, coordinates):
        coordinates = np.asarray(coordinates).reshape(-1)
        _check_shape(coordinates, (self.nvar,), label="active-active coordinates")
        if np.any(np.abs(coordinates.imag) > 1e-12):
            raise ValueError("active-active coordinates must be real")
        n, npair = self.ncas, len(self._lower[0])
        diagonal, real, imag = np.split(
            coordinates.real.reshape(self.nkpts - 1, n**2), (n, n + npair), axis=1)
        x = np.zeros((self.nkpts - 1, n, n), dtype=complex)
        a, b = self._lower
        x[:, a, b] = (real + 1j * imag) / np.sqrt(2.0)
        x[:, b, a] = (-real + 1j * imag) / np.sqrt(2.0)
        x[:, range(n), range(n)] = 1j * diagonal
        return np.tensordot(self.basis, x, axes=(1, 0))


class KLASSCFTransSymm_UnitaryGroupGenerators(KLASSCF_UnitaryGroupGenerators):
    """Orbital variables plus the CI vector of the reference cell only.

    The packed CI vector is sqrt(nk) times the reference-cell CSF vector.
    Packed vectors then have the same dot products as the full vectors with
    equal CI in all cells: pack(g) @ pack(x) sums over all cells, and no other
    factor of nk is needed in gradients or Hessian-vector products.

    pack_ci reads the reference cell from a list over cells; unpack_ci returns
    such a list, whose entries share one read-only array.
    """

    def __init__(self, klas, mo_coeff=None, ci=None, mo_phase=None):
        self.ref_cell = klas.ref_cell
        self.nfrags = klas.nfrags
        super().__init__(klas, mo_coeff=mo_coeff, ci=ci, mo_phase=mo_phase)
        # The parent routines below then work on a list with one cell.
        if self.ci is not None:
            self.ci = [self.ci[self.ref_cell]]

    def _init_orb(self, klas, mo_coeff, ci):
        nonfrozen = self._init_external_orb(klas)
        if not np.all(nonfrozen[self.ncore:self.ncore + klas.ncas]):
            raise NotImplementedError(
                "translation-symmetric k-LASSCF does not support frozen active orbitals")
        self.active_active_map = TransSymmActiveRotationMap(self.nkpts, klas.ncas)

    def _init_ci(self, klas, mo_coeff, ci):
        if self.frozen_ci:
            raise NotImplementedError(
                "translation-symmetric k-LASSCF does not support frozen CI")
        super()._init_ci(klas, mo_coeff, ci)
        self.ci_transformers = [self.ci_transformers[self.ref_cell]]

    def pack_ci(self, ci_sub):
        if len(ci_sub) != self.nfrags:
            raise ValueError("CI input must contain one entry per cell")
        return np.sqrt(self.nkpts) * super().pack_ci([ci_sub[self.ref_cell]])

    def unpack_ci(self, x_ci):
        (c,), = super().unpack_ci(np.asarray(x_ci) / np.sqrt(self.nkpts))
        c.setflags(write=False)
        return [[c] for _ in range(self.nfrags)]


class PBCLASSCFTransSymm(PBCLASSCFNoSymm):
    """Periodic LASSCF object with one CI vector shared by all cells.

    Restricted to one root and one LAS fragment per cell. States that break
    translation symmetry need a larger cell or PBCLASSCFNoSymm.
    """

    trans_sym = True
    ref_cell = 0
    _ugg = KLASSCFTransSymm_UnitaryGroupGenerators

    set_ref_cell = PBCLASCITransSymm.set_ref_cell
    _sanity_check_active_space_consistency = (
        PBCLASCITransSymm._sanity_check_active_space_consistency)

    def __init__(self, *args, ref_cell=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.set_ref_cell(ref_cell)
        self.check_trans_symm()

    def _check_exxdiv(self):
        if self._scf.exxdiv is not None:
            raise NotImplementedError(
                "translation-symmetric k-LASSCF does not support exxdiv="
                f"{self._scf.exxdiv!r}; set kmf.exxdiv = None before the SCF")

    def get_veff(self, *args, **kwargs):
        # Every energy and derivative passes here, so later changes are caught.
        self._check_exxdiv()
        return super().get_veff(*args, **kwargs)

    def check_trans_symm(self, mo_coeff=None):
        """Raise unless there is one root and all cells are equivalent."""
        self._check_exxdiv()
        if mo_coeff is None:
            mo_coeff = self._scf.mo_coeff
        roots = [len(box.fcisolvers) for box in self.fciboxes]
        if self.nroots != 1 or len(self.weights) != 1 or set(roots) != {1}:
            raise NotImplementedError(
                "translation-symmetric k-LASSCF supports one root")
        if getattr(self, "charge", 0):
            raise ValueError(
                "translation-symmetric k-LASSCF does not support a charged cell")
        self._sanity_check_active_space_consistency(np.asarray(mo_coeff))
        smults = {box.fcisolvers[0].smult for box in self.fciboxes}
        if len(smults) != 1:
            raise ValueError(
                f"all cells must have the same spin multiplicity; got {sorted(smults)}")
        return self

    def get_h2frag(self, mo_coeff=None):
        """Two-electron integrals of one cell in the Wannier basis, (ncas,)*4."""
        if mo_coeff is None:
            mo_coeff = self.mo_coeff
        active = slice(self.ncore, self.ncore + self.ncas)
        return build_fragment_eris(self, np.asarray(mo_coeff)[:, :, active])

    def get_ref_ci(self, ci=None):
        """Reference-cell CI vector, after checking that all cells share it.

        A different overall phase per cell is allowed.
        """
        if ci is None:
            ci = self.ci
        if len(ci) != self.nfrags or any(len(roots) != 1 for roots in ci):
            raise ValueError("CI input must contain one root for every cell")
        ref = np.asarray(ci[self.ref_cell][0])
        for cell, (c,) in enumerate(ci):
            overlap = np.vdot(ref, c)
            phase = overlap / abs(overlap) if abs(overlap) else 1.0
            error = np.linalg.norm(c - phase * ref)
            if not error < 1e-8 * np.linalg.norm(ref):
                raise ValueError(
                    f"CI vector of cell {cell} differs from cell "
                    f"{self.ref_cell} (error {error:.1e})")
        return ref

    def make_ref_casdm12(self, ci=None):
        """Spin-separated 1-RDM and spin-summed 2-RDM of the reference cell."""
        ref = [[self.get_ref_ci(ci)]]
        casdm1s = self.states_make_casdm1s_sub(ci=ref)[0][0]
        casdm2 = self.states_make_casdm2_sub(ci=ref)[0][0]
        return casdm1s, casdm2

    def make_dm1s_kpts(self, mo_coeff, casdm1s, include_core=True):
        """Spin-separated AO density at each k-point, (2, nkpts, nao, nao)."""
        mo_core = mo_coeff[:, :, :self.ncore]
        mo_cas = mo_coeff[:, :, self.ncore:self.ncore + self.ncas]
        # casdm1s is <p^+ q>; the AO density needs its transpose.
        dm = np.einsum("kup,sqp,kvq->skuv", mo_cas, casdm1s, mo_cas.conj(),
                       optimize=True)
        if include_core:
            dm += mo_core @ mo_core.conj().transpose(0, 2, 1)
        return dm

    def get_h1frag(self, mo_coeff, casdm1s, veff_kpts, h2frag):
        """Spin-separated one-electron Hamiltonian seen by one cell.

        This is the k-averaged active block of hcore + veff without the mean
        field of the cell's own active electrons, shape (2, ncas, ncas).
        """
        mo_cas = mo_coeff[:, :, self.ncore:self.ncore + self.ncas]
        h1 = np.einsum("kup,skuv,kvq->spq", mo_cas.conj(),
                       self.get_hcore() + veff_kpts, mo_cas,
                       optimize=True) / self.nkpts
        return h1 - fragment_potential(casdm1s, h2frag)

    def contract_h_frag(self, h1frag, h2frag, c):
        """Apply a one-cell Hamiltonian to a determinant CI vector."""
        box = self.fciboxes[self.ref_cell]
        norb, nelec = self.ncas, self.nelecas_sub[self.ref_cell]
        absorbed = box.states_absorb_h1e(h1frag[None], h2frag, norb, nelec, 0.5)
        return box.states_contract_2e(
            absorbed, [c], norb, nelec,
            link_index=box.states_gen_linkstr(norb, nelec, False))[0]

    def make_ref_tdm1s_cm2(self, c0, c1):
        """First-order change of the one-cell 1-RDM and cumulant for c0 + c1.

        Any component of c1 along c0 is removed. Returns arrays with the
        conventions of make_ref_casdm12 and fragment_cumulant.
        """
        c1 = c1 - np.vdot(c0, c1) * c0
        box = self.fciboxes[self.ref_cell]
        solver = box.fcisolvers[0]
        norb = self.ncas
        nelec = box._get_nelec(solver, self.nelecas_sub[self.ref_cell])
        link = box.states_gen_linkstr(norb, self.nelecas_sub[self.ref_cell], False)
        tdm1s, tdm2s = solver.trans_rdm12s(
            c1, c0, norb, nelec, link_index=link[0])
        # As for casdm1s, the transpose gives <p^+ q>.
        tdm1s = np.asarray(tdm1s).swapaxes(-1, -2)
        tdm1s = tdm1s + tdm1s.conj().swapaxes(-1, -2)
        tdm2 = sum(np.asarray(block) for block in tdm2s) / 2.0
        tdm2 = tdm2 + tdm2.conj().transpose(1, 0, 3, 2)
        tdm2 = tdm2 + tdm2.transpose(2, 3, 0, 1)

        casdm1s = self.states_make_casdm1s_sub(ci=[[c0]])[0][0]
        product = np.multiply.outer(casdm1s.sum(axis=0), tdm1s.sum(axis=0))
        tcm2 = tdm2 - product - product.transpose(2, 3, 0, 1)
        for dm, tdm in zip(casdm1s, tdm1s):
            product = np.multiply.outer(dm, tdm).transpose(0, 3, 2, 1)
            tcm2 += product + product.transpose(2, 3, 0, 1)
        return tdm1s, tcm2

    def get_grad_ci(self, mo_coeff=None, ci=None, veff_kpts=None, h2frag=None):
        """CI gradient 2(H - E)c in determinants, as a list over cells.

        All entries share one read-only array. veff_kpts is the potential of
        the total density, shape (2, nkpts, nao, nao).
        """
        if mo_coeff is None:
            mo_coeff = self.mo_coeff
        mo_coeff = np.asarray(mo_coeff)
        c = self.get_ref_ci(ci)
        casdm1s = self.states_make_casdm1s_sub(ci=[[c]])[0][0]
        if veff_kpts is None:
            veff_kpts = self.get_veff(
                self.cell, dm_kpts=self.make_dm1s_kpts(mo_coeff, casdm1s))
        if h2frag is None:
            h2frag = self.get_h2frag(mo_coeff)
        h1frag = self.get_h1frag(mo_coeff, casdm1s, veff_kpts, h2frag)
        hc = self.contract_h_frag(h1frag, h2frag, c)
        gradient = 2.0 * (hc - np.vdot(c, hc) * c)
        gradient.setflags(write=False)
        return [[gradient] for _ in range(self.nfrags)]

    def get_grad_orb(self, mo_coeff=None, ci=None, veff_kpts=None, paaa=None,
                     hermi=-1):
        """Orbital gradient (hermi=-1), F (0) or its Hermitian part (1).

        F(k) = sum_s h_s(k) D_s + sum_(k2,k3) (pa|aa) * cumulant / nk

        h_s is hcore + veff of the total density. The cumulant is the same for
        all momenta, so the integrals are needed only summed over k2 and k3
        (paaa, from build_summed_paaa). As in the parent class the result is
        not divided by the number of k-points.
        """
        if hermi not in (-1, 0, 1):
            raise ValueError("kwarg 'hermi' must be -1, 0, or +1")
        if mo_coeff is None:
            mo_coeff = self.mo_coeff
        mo_coeff = np.asarray(mo_coeff)
        casdm1s, casdm2 = self.make_ref_casdm12(ci)
        if veff_kpts is None:
            veff_kpts = self.get_veff(
                self.cell, dm_kpts=self.make_dm1s_kpts(mo_coeff, casdm1s))
        if paaa is None:
            paaa = build_summed_paaa(self, mo_coeff, self.ncore, self.ncas)

        mo_h = mo_coeff.conj().transpose(0, 2, 1)
        h1s = mo_h @ (self.get_hcore() + veff_kpts) @ mo_coeff
        fock = generalized_fock(
            h1s, paaa, casdm1s, fragment_cumulant(casdm1s, casdm2), self.ncore)

        fock_h = fock.conj().transpose(0, 2, 1)
        if hermi == -1:
            return fock - fock_h
        return fock if hermi == 0 else 0.5 * (fock + fock_h)

    def get_grad(self, mo_coeff=None, ci=None, ugg=None, veff_kpts=None,
                 paaa=None, h2frag=None):
        """Packed gradient of the energy of all cells, orbitals before CI."""
        if mo_coeff is None:
            mo_coeff = self.mo_coeff
        mo_coeff = np.asarray(mo_coeff)
        if ci is None:
            ci = self.ci
        if ugg is None:
            ugg = self.get_ugg(mo_coeff=mo_coeff, ci=ci)
        if veff_kpts is None:
            casdm1s = self.states_make_casdm1s_sub(ci=[[self.get_ref_ci(ci)]])[0][0]
            veff_kpts = self.get_veff(
                self.cell, dm_kpts=self.make_dm1s_kpts(mo_coeff, casdm1s))
        if paaa is None:
            paaa = build_summed_paaa(self, mo_coeff, self.ncore, self.ncas)
        if h2frag is None:
            # Completing the sum over momenta gives the one-cell integrals.
            active = slice(self.ncore, self.ncore + self.ncas)
            h2frag = paaa[:, active].sum(axis=0) / self.nkpts**2
        gorb = self.get_grad_orb(mo_coeff, ci, veff_kpts=veff_kpts, paaa=paaa)
        gci = self.get_grad_ci(mo_coeff, ci, veff_kpts=veff_kpts, h2frag=h2frag)
        return ugg.pack_gradient(gorb, gci)

    def fixed_ci_energy(self, mo_coeff=None, ci=None, h2frag=None):
        """Energy per cell at fixed orbitals and CI.

        E = E_core + tr(h D) + tr(v[D] D)/2 + sum(W * cumulant)/2

        D is the active density. The mean field v[D] is built in k-space and
        contains the interaction with all cells, so only the one-cell
        integrals W (h2frag) are needed.
        """
        if mo_coeff is None:
            mo_coeff = self.mo_coeff
        mo_coeff = np.asarray(mo_coeff)
        if h2frag is None:
            h2frag = self.get_h2frag(mo_coeff)
        casdm1s, casdm2 = self.make_ref_casdm12(ci)
        h1e_kpts, energy = self.h1e_kpts_for_cas(mo_coeff=mo_coeff)
        energy += np.einsum("kpq,pq->", h1e_kpts, casdm1s.sum(axis=0))

        dm = self.make_dm1s_kpts(mo_coeff, casdm1s, include_core=False)
        veff = self.get_veff(self.cell, dm_kpts=dm)
        energy += 0.5 * np.einsum("skuv,skvu->", veff, dm)
        energy /= self.nkpts
        energy += 0.5 * np.vdot(h2frag.conj(), fragment_cumulant(casdm1s, casdm2))
        return float(energy.real)

    def state_average_(self, *args, **kwargs):
        raise NotImplementedError(
            "translation-symmetric k-LASSCF supports one root")

    state_average = state_average_


# Inherited versions of these build or require full active-space tensors.
# Replace them one at a time; do not fall back to the parent class.
for _name in (
        # Integrals and Hamiltonians
        "get_h2cas", "h2e_for_cas", "get_h2eff", "ao2mo", "_get_h2eff_df",
        "get_h2eff_slice", "h1e_for_las", "get_h1las", "get_h1eff",
        # Energies and CI guess
        "energy_elec", "states_energy_elec",
        "get_init_guess_ci",
        # Density matrices of the complete active space
        "states_make_casdm2", "state_make_casdm2", "make_casdm2",
        "make_casdm2s", "make_casdm3", "make_casdm3s",
        # Derivatives and optimization
        "get_hop",
        "kernel", "lassi"):
    setattr(PBCLASSCFTransSymm, _name, _not_implemented(_name))
del _name
