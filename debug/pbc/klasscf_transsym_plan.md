# Translation-symmetric k-LASSCF (`trans_sym=True`)

**Goal:** same energies and derivatives as `PBCLASSCFNoSymm`, without ever forming an (nk·ncas)⁴ tensor.
**Scope:** one root, one fragment per cell, same CI vector in every cell. The current class stays unchanged as the reference.
**After every step:** run `examples/pbc/54a`, `54b` and `54c`, tick the step here, then commit.

1. [x] **Class skeleton** (new file `klasscf_transsym.py`)
   - Add `PBCLASSCFTransSymm(PBCLASSCFNoSymm)`; `kLASSCF(trans_sym=True)` returns it.
   - Reject several roots, charged cells, unequal cells and `exxdiv` with clear errors.
   - Methods not written yet raise `NotImplementedError`, never fall back to the full-tensor code.
2. [x] **Fragment integrals and energy**
   - Build the n⁴ reference-cell H2 directly from the density-fitting factors.
   - Take the other cells' mean field from the k-space `veff`; add `fixed_ci_energy`.
   - Gate: `energy` check passes.
3. [x] **Reference-cell variables and gradient**
   - Parameterization with one CI vector; it is stored as sqrt(nk) * c, so dot products equal those over all cells.
   - Use the local cumulant (n⁴) in the orbital gradient. Orbital phases cancel for one-cell quantities (found in step 2), so no gauge transform is needed.
   - The gradient uses `paaa` summed over two momenta, built from the density-fitting factors (no nk³ file).
   - Gate: `gradient` check passes for all three sectors.
4. [x] **Hessian-vector product**
   - One formula, the linearized gradient plus a commutator, covers all sectors. The folded (nk·n²)² active-active matrices are not needed.
   - `tcm2` and `h2_prime` reduce to n⁴ blocks (checked against the full tensors).
   - Uses `SummedERIs`: `ppaa` summed over one momentum, and density-fitting factors in place of `papa`/`paap`. No nk³ files.
   - Gate: all nine `hessian` entries pass.
5. [x] **Optimizer**
   - `kernel` is shared with the old class. Its full-tensor calls (integrals, densities, `ci_cycle`, `_fixed_ci_energies`) use a method of the klas object if it has one.
   - One CI problem is solved per macroiteration and shared by all cells.
   - The Hessian diagonal is exact and needs no Hessian-vector products for the active-active part.
   - Gate: `--full` passes, and the existing `tests/kLASSCF` tests still pass.
6. [ ] **Memory of the nk² integrals** (`SummedERIs`, built in step 4, is held in RAM)
   - Respect `max_memory` (spill to disk if needed).
   - Gate: same checks, plus peak memory and time against the old class at growing nk.
7. [ ] **Large run and downstream**
   - Try 3x3x3 with 10 active orbitals per cell and record peak memory.
   - k-LASSI and PDFT: add an explicit unpack for small systems; port them separately later.

**Main risks:** missed symmetry breaking (check final states with the old class on small meshes).

**Status:** no step of the optimization uses nk³ integrals or (nk·ncas)⁴ tensors any more.
