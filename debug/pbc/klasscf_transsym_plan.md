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
4. [ ] **Hessian-vector product**, one sector at a time
   - ext-ext, then ext-CI, CI-CI, and last the active-active terms with folded (nk·n²)² matrices.
   - Confirm that `tcm2` and `h2_prime` reduce to n⁴ blocks; so far this is only derived on paper.
   - Gate: all nine `hessian` entries pass.
5. [ ] **Optimizer**
   - Move the full-H2 calls in `kernel` (`ci_cycle`, `_fixed_ci_energies`, Hessian diagonal) behind small overridable methods; old results must not change.
   - Gate: `--full` passes, and the existing `tests/kLASSCF` tests still pass.
6. [ ] **Half-summed `ppaa`/`papa`/`paap`** (nk³ to nk² storage)
   - Build them directly from density-fitting factors; keep the nk² slices the Hessian diagonal needs.
   - Gate: same checks, plus peak memory and time against the old class at growing nk.
7. [ ] **Large run and downstream**
   - Try 3x3x3 with 10 active orbitals per cell and record peak memory.
   - k-LASSI and PDFT: add an explicit unpack for small systems; port them separately later.

**Main risks:** missed symmetry breaking (check final states with the old class on small meshes).

**Order:** energy and gradient no longer need nk³ files, but steps 4-5 use the existing ones for the Hessian, so large systems only benefit after step 6. This order keeps each step easy to check.
