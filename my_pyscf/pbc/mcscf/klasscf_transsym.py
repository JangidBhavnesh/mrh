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

    def check_trans_symm(self, mo_coeff=None):
        """Raise unless there is one root and all cells are equivalent."""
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
        "fixed_ci_energy", "energy_elec", "states_energy_elec",
        "get_init_guess_ci",
        # Density matrices of the complete active space
        "states_make_casdm2", "state_make_casdm2", "make_casdm2",
        "make_casdm2s", "make_casdm3", "make_casdm3s",
        # Derivatives and optimization
        "get_ugg", "get_grad", "get_grad_orb", "get_grad_ci", "get_hop",
        "kernel", "lassi"):
    setattr(PBCLASSCFTransSymm, _name, _not_implemented(_name))
del _name
