"""Shared driver for examples 54a/54b/54c: k-LASSCF with vs without
translation-symmetry-adapted storage.

OLD is KLASSCF(..., trans_sym=False), NEW is KLASSCF(..., trans_sym=True).
All cells carry the same CI vector, so both must describe the same state.

Checks
    energy    fixed orbitals and CI, no optimization
    gradient  Re<g|x> for one random direction x per sector
    hessian   Re<y|H|x> between all pairs of sectors
    optimize  converged energy (only with --full)

The first three use a random point: complex CI and randomly rotated orbitals,
so no term vanishes by stationarity. The sectors are external orbital
(ext), active-active orbital (AA), and CI. Comparing scalars keeps the test
independent of the packed-vector layout. It requires from the NEW class:
    klas.fixed_ci_energy(mo_coeff, ci)  energy per cell, no CI relaxation
    klas.get_ugg / get_grad / get_hop   same signatures as OLD
    ugg.pack(kappa, ci)                 accepts the CI list of all cells
    gradient and H @ x                  derivatives of the same function as OLD
                                        (sum over cells, not reference cell only)

Options
    --full       also compare converged energies (slow)
    --self-test  use OLD in place of NEW, to test this driver
Exit status: 0 all passed, 1 mismatch, 2 something is not implemented yet.
"""

# Author: Bhavnesh Jangid

import argparse
import time

import numpy as np
from scipy import linalg

from pyscf.pbc import scf

from mrh.my_pyscf.pbc import mcscf
from mrh.my_pyscf.pbc.mcscf import avas
from mrh.my_pyscf.pbc.mcscf.klasscf import _fixed_ci_energies

SECTORS = ("ext", "AA", "CI")
TOL_ENERGY = 1e-9
TOL_DERIV = 1e-7
TOL_OPT = 1e-7


def _make_klas(kmf, ncas, nelecas, kmesh, trans_sym):
    klas = mcscf.KLASSCF(kmf, ncas, nelecas, kmesh=kmesh, trans_sym=trans_sym)
    klas.conv_tol_grad = 1e-5
    klas.max_cycle_macro = 50
    return klas


def _random_point(klas, mo_coeff, rng):
    """Rotated orbitals, and one random complex CSF vector used in every cell."""
    guess = klas.get_init_guess_ci(mo_coeff, eri_cas=klas.get_h2cas(mo_coeff))
    ugg = klas.get_ugg(mo_coeff=mo_coeff, ci=guess)
    x = 0.05 * (rng.standard_normal(ugg.nvar_orb)
                + 1j * rng.standard_normal(ugg.nvar_orb))
    x[ugg.nvar_orb_external:] = x[ugg.nvar_orb_external:].real
    mo = np.asarray([c @ linalg.expm(k) for c, k in zip(mo_coeff, ugg.unpack_orb(x))])
    c = _random_ci(ugg, rng)
    c /= np.linalg.norm(c)
    return mo, [[c.copy()] for _ in range(klas.nfrags)]


def _random_ci(ugg, rng):
    packed = rng.standard_normal(ugg.nvar_ci) + 1j * rng.standard_normal(ugg.nvar_ci)
    return np.array(ugg.unpack_ci(packed)[0][0])


def _directions(ugg, ci, rng):
    """One full-cell (kappa, ci) direction per sector, equal CI in all cells."""
    zero_orb = np.zeros(ugg.nvar_orb, dtype=complex)
    zero_ci = [[np.zeros_like(roots[0])] for roots in ci]
    ext, aa = zero_orb.copy(), zero_orb.copy()
    n = ugg.nvar_orb_external
    ext[:n] = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    aa[n:] = rng.standard_normal(aa.size - n)
    dc = _random_ci(ugg, rng)
    dc -= np.vdot(ci[0][0], dc) * ci[0][0]
    dc /= np.linalg.norm(dc)
    for x in (ext, aa):
        norm = np.linalg.norm(x)
        assert norm > 0, "an orbital sector is empty"
        x /= norm
    return [(ugg.unpack_orb(ext), zero_ci), (ugg.unpack_orb(aa), zero_ci),
            (ugg.unpack_orb(zero_orb), [[dc.copy()] for _ in ci])]


def _energy(klas, mo, ci):
    hook = getattr(klas, "fixed_ci_energy", None)
    if hook is not None:
        return float(np.real(hook(mo, ci)))
    if getattr(klas, "trans_sym", False):
        raise NotImplementedError("klas.fixed_ci_energy")
    return float(np.real(_fixed_ci_energies(klas, mo, ci, klas.get_h2cas(mo))[0]))


def _gradient(klas, mo, ci, directions):
    ugg = klas.get_ugg(mo_coeff=mo, ci=ci)
    g = klas.get_grad(mo_coeff=mo, ci=ci, ugg=ugg)
    return np.array([np.vdot(g, ugg.pack(*d)).real for d in directions])


def _hessian(klas, mo, ci, directions):
    ugg = klas.get_ugg(mo_coeff=mo, ci=ci)
    hop = klas.get_hop(mo_coeff=mo, ci=ci, ugg=ugg)
    xs = [ugg.pack(*d) for d in directions]
    hxs = [hop._matvec(x) for x in xs]
    return np.array([[np.vdot(y, hx).real for hx in hxs] for y in xs])


def _optimize(klas, mo, ci):
    klas.kernel(mo_coeff=mo, ci0=[[c.copy() for c in roots] for roots in ci])
    if not klas.converged:
        raise RuntimeError("k-LASSCF optimization did not converge")
    dms = np.asarray(klas.states_make_casdm1s_sub(ci=klas.ci))
    spread = abs(dms - dms[:1]).max()
    if spread > 1e-6:
        raise RuntimeError(f"cells are not equivalent: 1-RDM spread {spread:.1e}")
    return float(np.real(klas.e_tot))


def _timed(func, *args):
    t0 = time.perf_counter()
    value = func(*args)
    return value, time.perf_counter() - t0


def run(title, cell, kmesh, ncas, nelecas, active_labels, seed=1):
    parser = argparse.ArgumentParser(description=title)
    parser.add_argument("--full", action="store_true", help="also compare converged energies")
    parser.add_argument("--self-test", action="store_true", help="use OLD in place of NEW")
    args = parser.parse_args()
    start = time.perf_counter()

    kmf = scf.KRHF(cell, kpts=cell.make_kpts(kmesh, wrap_around=True)).density_fit()
    kmf.exxdiv = None
    kmf.conv_tol = 1e-10
    kmf.kernel()
    assert kmf.converged, "k-RHF did not converge"
    mo_avas = avas.kernel(kmf, active_labels, minao=cell.basis)[2]

    old = _make_klas(kmf, ncas, nelecas, kmesh, False)
    guess = np.asarray(old.localize_init_guess(active_labels, mo_coeff=mo_avas))
    ci_guess = old.get_init_guess_ci(guess, eri_cas=old.get_h2cas(guess))
    ci_guess = [[np.array(ci_guess[0][0], dtype=complex)] for _ in range(old.nfrags)]

    rng = np.random.default_rng(seed)
    mo, ci = _random_point(old, guess, rng)
    directions = _directions(old.get_ugg(mo_coeff=mo, ci=ci), ci, rng)

    nmo = guess.shape[-1]
    print(f"{title}\nkmesh {kmesh}, per cell: {old.ncore} core, {ncas} active, "
          f"{nmo - old.ncore - ncas} virtual; setup {time.perf_counter() - start:.1f} s")

    try:
        new = _make_klas(kmf, ncas, nelecas, kmesh, not args.self_test)
        missing = None
    except NotImplementedError as err:
        new, missing = None, err

    checks = [("energy", _energy, (mo, ci), TOL_ENERGY),
              ("gradient", _gradient, (mo, ci, directions), TOL_DERIV),
              ("hessian", _hessian, (mo, ci, directions), TOL_DERIV)]
    if args.full:
        checks.append(("optimize", _optimize, (guess, ci_guess), TOL_OPT))

    failed = pending = False
    print(f"{'check':10s}{'max |new-old|':>15s}{'old (s)':>9s}{'new (s)':>9s}  result")
    for name, func, fargs, tol in checks:
        ref, t_old = _timed(func, old, *fargs)
        try:
            if new is None:
                raise NotImplementedError(missing)
            value, t_new = _timed(func, new, *fargs)
        except NotImplementedError as err:
            pending = True
            print(f"{name:10s}{'--':>15s}{t_old:9.2f}{'--':>9s}  NOT IMPLEMENTED ({err})")
            continue
        diff = np.abs(np.asarray(value) - ref)
        ok = bool(np.all(diff < tol))  # False for NaN
        failed |= not ok
        print(f"{name:10s}{diff.max():15.2e}{t_old:9.2f}{t_new:9.2f}  {'ok' if ok else 'FAILED'}")
        if not ok:
            for index in np.argwhere(~(diff < tol)):
                label = "-".join(SECTORS[i] for i in index) or "value"
                i = tuple(index)
                print(f"    {label:8s} old {np.asarray(ref)[i]: .10f}"
                      f"  new {np.asarray(value)[i]: .10f}")
    print(f"total {time.perf_counter() - start:.1f} s")
    raise SystemExit(1 if failed else 2 if pending else 0)
