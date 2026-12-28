"""
H2 sheet on a 3x2 mesh: unequal directions expose k-point or cell ordering errors.
Compare k-LASSCF with and without translation-adapted storage.
Options: --full (also optimize; slow), --self-test. See klasscf_transsym_compare.py.
"""

# Author: Bhavnesh Jangid

import numpy as np

from pyscf.pbc import gto

from klasscf_transsym_compare import run

cell = gto.Cell()
cell.a = np.diag([4.0, 3.0, 10.0])
cell.atom = "H 0 0 0; H 1.5 0 0"
cell.basis = "6-31g"
cell.unit = "Angstrom"
cell.precision = 1e-10
cell.ke_cutoff = 20
cell.verbose = 0
cell.build()

run("H2 sheet, 3x2 k-points", cell, kmesh=(3, 2, 1), ncas=2, nelecas=(1, 1),
    active_labels=["H 1s"])
