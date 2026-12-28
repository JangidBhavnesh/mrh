"""Fixed-wavefunction MC-PDFT for momentum-resolved charged kLASSI."""

from functools import partial

import numpy as np
from pyscf.lib import logger

from mrh.my_pyscf.pbc.mcscf.kcasci import compute_band_energies
from mrh.my_pyscf.pbc.mcscf.klassi import KLASSI
from mrh.my_pyscf.pbc.mcpdft._dms import _prepare_klas_rdms
from mrh.my_pyscf.pbc.mcpdft.klaspdft import get_klas_mcpdft_child_class
from mrh.my_pyscf.pbc.mcpdft.kmcpdft import _energy_mcwfn_from_kpts
from mrh.my_pyscf.pbc.mcpdft.otfnalperiodic import _energy_ot_from_kpts


class kLASSIPDFT:
    """Evaluate MC-PDFT on a converged, fixed-orbital charged kLASSI object.

    The PDFT states are selected from the total-momentum blocks returned by
    kLASSI. Either kLASSI reference-generation path can supply those blocks.
    Each sector stores energies per primitive cell, with full-supercell
    totals available as e_tot_supercell.
    """

    def __init__(self, lsi, ot, *, grids_level=None, grids_attr=None):
        if not isinstance(lsi, KLASSI):
            raise TypeError("kLASSI-PDFT requires an existing KLASSI object")
        if not lsi.converged:
            raise ValueError("run the charged kLASSI kernel before constructing kLASSI-PDFT")
        self.lsi = lsi
        self._pdft = get_klas_mcpdft_child_class(
            lsi._las, ot, grids_level=grids_level, grids_attr=grids_attr)
        self.charged_pdft_results = []
        self.e_tot = self.e_ot = self.e_mcwfn = self.e_mcscf = None

    @property
    def otfnal(self):
        return self._pdft.otfnal

    @property
    def grids(self):
        return self._pdft.grids

    def _momentum_blocks(self, target_k):
        if not self.lsi.converged:
            raise ValueError("run the charged kLASSI kernel before evaluating PDFT")
        blocks = self.lsi.k_results
        if blocks is None:
            blocks = self.lsi.kernel_kpts()
        if target_k is not None:
            if not isinstance(target_k, (int, np.integer)):
                raise TypeError("target_k must be an integer momentum index")
            block = blocks[int(target_k) % self.lsi.nkpts]
            if not block["si"].shape[1]:
                raise ValueError(f"no kLASSI states at target_k {block['target_k']}")
            return (block,)
        return tuple(block for block in blocks if block["si"].shape[1])

    def _block_energies(self, blocks):
        """Return one (e_tot, e_ot, e_mcwfn) triple of arrays per block."""
        return [np.asarray([self._energy_components(block, state)
                            for state in range(block["si"].shape[1])]).T
                for block in blocks]

    def _energy_components(self, block, state):
        casdm1s = self.lsi.make_casdm1s(state=state, si=block["si"])
        casdm2 = self.lsi.make_casdm2(state=state, si=block["si"])
        mo = self.lsi.mo_coeff
        reference = self._pdft
        dm1s_k, cm2_k, kconserv = _prepare_klas_rdms(reference, casdm1s, casdm2,
                                                     mo, reference.ncore)
        cumulant = partial(reference.get_cumulant_energy, casdm1s, casdm2, cm2_k, mo)
        e_mcwfn = _energy_mcwfn_from_kpts(
            reference, dm1s_k, cm2_k, mo_coeff=mo, ot=self.otfnal, cumulant_energy=cumulant)
        e_ot = _energy_ot_from_kpts(
            self.otfnal, dm1s_k, cm2_k, mo, reference.ncore, kconserv,
            max_memory=self.lsi.max_memory)
        e_tot = (e_mcwfn + e_ot).real
        logger.note(reference, "kLASSI-PDFT target_k %d state %d E = %.12f E_ot = %.12f",
                    block["target_k"], state, e_tot, e_ot.real)
        return e_tot, e_ot.real, e_mcwfn.real

    def energy_tot(self, state=0, target_k=0):
        """Return (PDFT total, on-top energy) per cell for one momentum root."""
        if target_k is None:
            raise ValueError("energy_tot requires a single target_k")
        block, = self._momentum_blocks(target_k)
        e_tot, e_ot, _ = self._energy_components(block, state)
        return e_tot, e_ot

    def kernel(self, target_k=None):
        """Return (e_tot, e_ot, sector results) for one or all momentum blocks."""
        results = []
        blocks = self._momentum_blocks(target_k)
        for block, energies in zip(blocks, self._block_energies(blocks)):
            e_tot, e_ot, e_mcwfn = energies
            results.append({
                "target_k": block["target_k"], "kpt": block["kpt"].copy(),
                "scaled_k": block["scaled_k"].copy(), "charge": self.lsi.charge,
                "nkpts": self.lsi.nkpts, "e_tot": e_tot, "e_ot": e_ot,
                "e_mcwfn": e_mcwfn, "e_mcscf": block["e_tot"].copy(),
                "e_tot_supercell": e_tot * self.lsi.nkpts,
            })
        self.e_tot, self.e_ot, self.e_mcwfn, self.e_mcscf = (
            np.concatenate([result[key] for result in results])
            for key in ("e_tot", "e_ot", "e_mcwfn", "e_mcscf"))
        self.charged_pdft_results = results
        return self.e_tot, self.e_ot, results

    def band_energies(self, reference_energy, root=None, *, per_cell=False,
                      reference_target_k=None):
        """Convert PDFT energies to signed removal/addition poles.

        Supply the neutral PDFT energy per cell and, when applicable, its
        total-momentum index. The returned poles use full-supercell energy
        differences unless per_cell is True.
        """
        if not self.charged_pdft_results:
            raise ValueError("run the kLASSI-PDFT kernel before computing band energies")
        las = self.lsi._las
        return compute_band_energies(
            self.charged_pdft_results, reference_energy, root=root,
            kpts=las.kpts, cell=las.cell, per_cell=per_cell,
            reference_target_k=reference_target_k)
