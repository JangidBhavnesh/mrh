"""Neutral charge-transfer k-LASSI without the full active-space integrals.

KLASSINeutralCTTransSymm gives the results of KLASSINeutralCT(trans_symm=True): the
neutral k-LASCI state mixed with singlet states in which one electron moved from a
cell h to a neighbor p. It follows KLASSITransSymm, but bra and ket can now differ
on up to four cells. The integrals depend on what differs:

    nothing                     (g g|f f), (g f|f g)         CellPairERIs
    one moved electron          (c a|f f), (c f|f a)         CellPairERIs
    two moved electrons         (p h|h' p'), (p p'|h' h)     build_ct_pair_eris

The last row has no sum over other cells. With m neighbor directions (at most six)
it takes 2 m^2 nk ncas^4 numbers, because only the distance between the two pairs
matters. For ncas = 10 and m = 6 all integrals take

    k-mesh      KLASSINeutralCT     KLASSINeutralCTTransSymm
    3x3x3           85 GB               0.5 GB
    4x4x4          2.7 TB               2.0 GB

This is exact: no integral is screened or neglected.

Supported: what KLASSINeutralCT supports (nearest neighbors, singlet pairs, fixed
orbitals, one root), also with a kLASSCF(trans_sym=True) reference.
Not supported: the full real-space matrices (ham, ovlp and si stay None, as with
trans_symm=True), reduced density matrices, and PDFT.
"""

import numpy as np

from mrh.my_pyscf.pbc.mcscf.klassi_neutral import KLASSINeutralCT
from mrh.my_pyscf.pbc.mcscf.klassi_transsym import (
    CellPairERIs, PBCLASCICellPair, cell_pair_matrix_element,
)
from mrh.my_pyscf.pbc.mcscf.mc_ao2mo_opt import build_ct_pair_eris

# Author: Bhavnesh Jangid


class KLASSINeutralCTTransSymm(KLASSINeutralCT):
    """KLASSINeutralCT(trans_symm=True) without the full active-space integrals.

    See the note at the top of this module.
    """

    _eris = None

    def __init__(self, las, *, trans_symm=True):
        super().__init__(las, trans_symm=trans_symm)
        if not self.trans_symm:
            raise ValueError("KLASSINeutralCTTransSymm requires trans_symm=True; "
                             "use KLASSINeutralCT otherwise")

    def _make_lasci(self, *args, **kwargs):
        state = PBCLASCICellPair(*args, **kwargs)
        state.eris = self._eris
        return state

    def _product_contraction(self, ci, nelec_frs, states):
        las, eris, ncell = self._las, self._eris, self._lattice.ncell
        active = np.asarray(las.mo_coeff)[:, :, las.ncore:las.ncore + las.ncas]
        moved = np.empty_like(eris.relative)
        # relative[g, f] is the cell of R_f - R_g.
        np.put_along_axis(moved, eris.relative, np.arange(ncell)[None], axis=1)
        targets = [particle for _, particle in self.pairs[::ncell]]
        direct, crossed = build_ct_pair_eris(las, active, eris.phase, targets, moved)

        def ct_blocks(bra, ket):
            # Basis states follow the neutral one in the order of self.pairs.
            bra, ket = states[bra] - 1, states[ket] - 1
            hole, particle = self.pairs[bra]
            hole2, particle2 = self.pairs[ket]
            index = (bra // ncell, ket // ncell, eris.relative[hole, hole2])
            return particle, hole, hole2, particle2, direct[index], crossed[index]

        h1, ecore = las.h1e_for_cas(mo_coeff=las.mo_coeff)
        return cell_pair_matrix_element(h1, eris, ci, nelec_frs, ecore, ct_blocks)

    def _matrix_elements(self, basis):
        element = super()._matrix_elements(basis)
        ncell, relative = self._lattice.ncell, self._eris.relative
        cache = {}

        def matrix_element(bra, ket):
            """Use <i,0|H|j,R> = <j,0|H|i,-R>* for pairs of CT states."""
            if not bra or not ket:
                return element(bra, ket)
            (i, g), (j, f) = divmod(bra - 1, ncell), divmod(ket - 1, ncell)
            key, reverse = (i, j, relative[g, f]), (j, i, relative[f, g])
            if reverse in cache:
                return cache[reverse].conj()
            if key not in cache:
                cache[key] = element(bra, ket)
            return cache[key]

        return matrix_element

    def kernel(self):
        """Return sorted energies in Ha per cell; see KLASSINeutralCT."""
        try:
            self._eris = CellPairERIs(self._las)
            return super().kernel()
        finally:
            for state in self.ct_states or []:
                state.eris = None
            self._eris = None


kLASSINeutralCTTransSymm = KLASSINeutralCTTransSymm
