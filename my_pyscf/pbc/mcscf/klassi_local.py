"""Transition tensors of one cell from the compiled complex FCI density-matrix kernels.

local_tensors gives <bra|O|ket> for the operator strings needed by k-LASSI and
k-LASSI-PDFT, with one axis per operator:

    (nothing)                       overlap
    a^+_s  or  a_s                  one operator
    a^+_s a_s                       transition 1-RDM
    a^+_s a^+_t a_t                 transition 1-RDMs of t between a_s|bra> and |ket>
    a^+_t a_t a_s                   transition 1-RDMs of t between |bra> and a_s|ket>
    a^+_s a^+_t a_t a_s             transition 2-RDM

s and t are spins, which may be equal. No more than one extra CI vector is held per
thread. The 2-RDM kernel has its own OpenMP threads. The others are serial, so all
their calls, for all cells and orbitals, are distributed over Python threads.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
from pyscf import lib
from pyscf.fci import cistring

from mrh.my_pyscf.pbc.fci import rdm_helper

# Author: Bhavnesh Jangid

# Threads do not pay off for CI vectors with fewer determinants.
MIN_THREADED_SIZE = 10000


@lru_cache(maxsize=64)
def _link_index(norb, nelec):
    return cistring.gen_linkstr_index(range(norb), nelec)


@lru_cache(maxsize=64)
def _annihilation_index(norb, nelec):
    """For every orbital: source strings, target strings, and signs of a_p."""
    table = cistring.gen_des_str_index(range(norb), nelec)
    result = []
    for orbital in range(norb):
        entries = table[:, :, 1] == orbital
        result.append((np.flatnonzero(entries.any(axis=1)),
                       table[entries, 2], table[entries, 3].astype(float)))
    return result


def annihilate(ci, norb, nelec, spin, orbital):
    """Return a_p|ci> for a complex CI matrix with at least one such electron."""
    source, target, sign = _annihilation_index(norb, nelec[spin])[orbital]
    shape = list(ci.shape)
    shape[spin] = cistring.num_strings(norb, nelec[spin] - 1)
    result = np.zeros(shape, dtype=complex)
    if spin == 0:
        result[target] = ci[source] * sign[:, None]
    else:
        if nelec[0] % 2:
            sign = -sign
        result[:, target] = ci[:, source] * sign
    return result


def _remove(nelec, spin):
    return tuple(n - (s == spin) for s, n in enumerate(nelec))


def _trans_rdm1(bra, ket, norb, nelec, spin):
    """<bra|p^+ q|ket> for one spin, as [p, q]."""
    link = tuple(_link_index(norb, n) for n in nelec)
    name = ('FCItrans_rdm1a_cplx', 'FCItrans_rdm1b_cplx')[spin]
    return rdm_helper.trans_rdm1_spin1(name, bra, ket, norb, nelec, link).T


def _trans_rdm2(bra, ket, norb, nelec, first, second):
    """<bra|p^+ r^+ s q|ket> as [p, r, s, q]; p, q have spin first and r, s second."""
    link = tuple(_link_index(norb, n) for n in nelec)
    if first == second:
        name = ('FCItdm12kern_a_cplx', 'FCItdm12kern_b_cplx')[first]
        dm1, dm2 = rdm_helper.trans_rdm12_spin1(name, bra, ket, norb, nelec, link)
        dm2 = rdm_helper.reorder_tdm(dm1, dm2)[1]
    else:
        dm2 = rdm_helper.trans_rdm12_spin1(
            'FCItdm12kern_ab_cplx', bra, ket, norb, nelec, link)[1]
        if first == 1:
            dm2 = dm2.transpose(2, 3, 0, 1)
    return dm2.transpose(0, 2, 3, 1)


def _split(bra, ket, norb, nelec_bra, nelec_ket, operators):
    """Return the independent serial calls that give one tensor.

    The results are stacked along the first axis if stack is 0 and along the last if
    it is -1; None means a single call. Returns (calls, stack), or None if this
    operator string is not supported or gives zero.
    """
    spins = [spin for spin, _ in operators]
    creates = [create for _, create in operators]
    nelec = list(nelec_ket)
    for spin, create in reversed(operators):
        if nelec[spin] == (norb if create else 0):
            return None
        nelec[spin] += 1 if create else -1
    if tuple(nelec) != tuple(nelec_bra):
        return None

    if not operators:
        return [lambda: np.asarray(np.vdot(bra, ket))], None
    if creates == [True]:
        return [lambda p=p: np.vdot(annihilate(bra, norb, nelec_bra, spins[0], p), ket)
                for p in range(norb)], 0
    if creates == [False]:
        return [lambda p=p: np.vdot(bra, annihilate(ket, norb, nelec_ket, spins[0], p))
                for p in range(norb)], 0
    if creates == [True, False] and spins[0] == spins[1]:
        return [lambda: _trans_rdm1(bra, ket, norb, nelec_ket, spins[0])], None
    if creates == [True, True, False] and spins[1] == spins[2]:
        return [lambda p=p: _trans_rdm1(annihilate(bra, norb, nelec_bra, spins[0], p),
                                        ket, norb, nelec_ket, spins[1])
                for p in range(norb)], 0
    if creates == [True, False, False] and spins[0] == spins[1]:
        return [lambda q=q: _trans_rdm1(bra, annihilate(ket, norb, nelec_ket, spins[2], q),
                                        norb, _remove(nelec_ket, spins[2]), spins[0])
                for q in range(norb)], -1
    if creates == [True, True, False, False] and spins[:2] == spins[:1:-1]:
        # This kernel is threaded itself and must not run in the thread pool.
        return None, None
    return None


def local_tensors(requests):
    """Return the tensors of (bra, ket, norb, nelec_bra, nelec_ket, operators).

    An operator string is a sequence of (spin, create), written from left to right.
    The entry is None if the string is not one of those listed in this module or if
    it vanishes because there are too few electrons or holes.
    """
    results = [None] * len(requests)
    calls, owners = [], []
    largest = 0
    for index, (bra, ket, *rest) in enumerate(requests):
        bra, ket = (np.asarray(c, dtype=complex, order='C') for c in (bra, ket))
        norb, nelec_bra, nelec_ket, operators = rest
        split = _split(bra, ket, norb, nelec_bra, nelec_ket, operators)
        if split is None:
            continue
        tasks, stack = split
        if tasks is None:
            results[index] = _trans_rdm2(
                bra, ket, norb, nelec_ket, operators[0][0], operators[1][0])
            continue
        owners.append((index, len(calls), len(calls) + len(tasks), stack))
        calls.extend(tasks)
        largest = max(largest, bra.size, ket.size)
    nthreads = min(lib.num_threads(), len(calls))
    if nthreads > 1 and largest >= MIN_THREADED_SIZE:
        with ThreadPoolExecutor(nthreads) as pool:
            values = list(pool.map(lambda call: call(), calls))
    else:
        values = [call() for call in calls]
    for index, start, stop, stack in owners:
        results[index] = values[start] if stack is None else np.stack(values[start:stop], stack)
    return results
