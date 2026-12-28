"""k-LASSCF with translation-symmetric storage (under development).

Every cell carries the same CI vector, so only reference-cell quantities are
needed and no (nkpts*ncas)**4 tensor should ever be formed. See
debug/pbc/klasscf_transsym_plan.md for the implementation steps.
"""

import numpy as np

from mrh.my_pyscf.pbc.mcscf.klasci import PBCLASCITransSymm
from mrh.my_pyscf.pbc.mcscf.klasscf import PBCLASSCFNoSymm
from mrh.my_pyscf.pbc.mcscf.mc_ao2mo_opt import build_fragment_eris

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


class PBCLASSCFTransSymm(PBCLASSCFNoSymm):
    """Periodic LASSCF object with one CI vector shared by all cells.

    Restricted to one root and one LAS fragment per cell. States that break
    translation symmetry need a larger cell or PBCLASSCFNoSymm.
    """

    trans_sym = True
    ref_cell = 0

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

        # casdm1s is <p^+ q>; the AO density needs its transpose.
        mo_cas = mo_coeff[:, :, self.ncore:self.ncore + self.ncas]
        dm = np.einsum("kup,sqp,kvq->skuv", mo_cas, casdm1s, mo_cas.conj(),
                       optimize=True)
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
        "get_ugg", "get_grad", "get_grad_orb", "get_grad_ci", "get_hop",
        "kernel", "lassi"):
    setattr(PBCLASSCFTransSymm, _name, _not_implemented(_name))
del _name
