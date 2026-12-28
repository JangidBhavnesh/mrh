"""
N2 chain with five core orbitals: tests core-active and core-virtual terms.
Compare k-LASSCF with and without translation-adapted storage.
Options: --full (also optimize; slow), --self-test. See klasscf_transsym_compare.py.
"""

# Author: Bhavnesh Jangid

import numpy as np

from pyscf.pbc import gto

from klasscf_transsym_compare import run

cell = gto.Cell()
cell.a = np.diag([4.0, 10.0, 10.0])
cell.atom = "N 0 0 0; N 1.2 0 0"
cell.basis = "sto-3g"
cell.unit = "Angstrom"
cell.precision = 1e-10
cell.ke_cutoff = 20
cell.verbose = 0
cell.build()

run("N2 chain, pi active space", cell, kmesh=(3, 1, 1), ncas=4, nelecas=(2, 2),
    active_labels=["N 2py", "N 2pz"])
