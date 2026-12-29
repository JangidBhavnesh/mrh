#!/usr/bin/env python

import unittest
from itertools import product
from unittest.mock import patch

import numpy as np

from pyscf import lib
from pyscf.fci import cistring

from mrh.my_pyscf.pbc.mcscf import klassi, klassi_local

# Author: Bhavnesh Jangid

# Test-1: For random complex CI vectors, every tensor from the compiled kernels equals
#         the one from explicit operator strings, for all spins and several electron
#         counts, serial and threaded.
# Test-2: Strings that vanish give zero, and unsupported strings use the fallback.
# Test-3: Transitions with a shared cache compute the tensors of equal CI vectors once.

NORB = 5


def random_ci(rng, nelec, norb=NORB):
    x = rng.standard_normal((2, *[cistring.num_strings(norb, n) for n in nelec]))
    x = x[0] + 1j * x[1]
    return x / np.linalg.norm(x)


def supported_strings():
    yield ()
    for s in range(2):
        yield ((s, True),)
        yield ((s, False),)
        yield ((s, True), (s, False))
        for t in range(2):
            yield ((s, True), (t, True), (t, False))
            yield ((t, True), (t, False), (s, False))
            yield ((s, True), (t, True), (t, False), (s, False))


def bra_electrons(nelec, operators):
    nelec = list(nelec)
    for spin, create in operators:
        nelec[spin] += 1 if create else -1
    return tuple(nelec)


class KnownValues(unittest.TestCase):

    def check(self, nelec, operators, rng):
        nelec_bra = bra_electrons(nelec, operators)
        if min(nelec_bra) < 0 or max(nelec_bra) > NORB:
            return False
        bra, ket = random_ci(rng, nelec_bra), random_ci(rng, nelec)
        transition = klassi._ProductTransition([bra], [ket], [NORB], [nelec_bra], [nelec])
        expected = transition._operator_string_tensor(0, operators)
        actual = transition.local_tensor(0, operators)
        self.assertEqual(actual.shape, (NORB,) * len(operators))
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
        return abs(expected).max() > 1e-3

    def test_compiled_kernels(self):
        rng = np.random.default_rng(5)
        for size in (1, 10**9):  # threaded and serial
            with patch.object(klassi_local, "MIN_THREADED_SIZE", size), \
                    lib.with_omp_threads(4):
                for operators in supported_strings():
                    for nelec in ((2, 2), (3, 2), (2, 3), (1, 4)):
                        with self.subTest(operators=operators, nelec=nelec):
                            nonzero = self.check(nelec, operators, rng)
                            if nelec == (2, 2):
                                self.assertTrue(nonzero)
                                with patch.object(klassi._ProductTransition,
                                                  "_operator_string_tensor",
                                                  side_effect=AssertionError("fallback")):
                                    bra = random_ci(rng, bra_electrons(nelec, operators))
                                    klassi._ProductTransition(
                                        [bra], [random_ci(rng, nelec)], [NORB],
                                        [bra_electrons(nelec, operators)],
                                        [nelec]).local_tensor(0, operators)

    def test_vanishing_and_other_strings(self):
        rng = np.random.default_rng(6)
        for nelec in ((1, 0), (0, 1), (0, 0), (1, 1), (NORB, 1)):
            for operators in supported_strings():
                with self.subTest(operators=operators, nelec=nelec):
                    self.check(nelec, operators, rng)
        for operators in (((0, True), (1, False)), ((0, True), (1, True)),
                          ((1, False), (0, False)), ((0, True), (1, False), (1, True))):
            self.assertTrue(self.check((2, 2), operators, rng))

    def test_shared_cache(self):
        rng = np.random.default_rng(7)
        nelec = (2, 2)
        frozen, first, second = (random_ci(rng, nelec) for _ in range(3))
        requests = [(f, ops) for f in range(2)
                    for ops in ([(0, True), (0, False)],
                                [(0, True), (1, True), (1, False), (0, False)])]
        cache = {}
        count = []
        compute = klassi_local.local_tensors

        def counted(items):
            count.append(len(items))
            return compute(items)

        with patch.object(klassi_local, "local_tensors", counted):
            for root in (first, second):
                # A view of the same CI vector, as for translated products
                pair = [frozen.view(), root]
                transition = klassi._ProductTransition(
                    pair, pair, [NORB] * 2, [nelec] * 2, [nelec] * 2, cache)
                transition.prefetch(requests)
                for f, ops in requests:
                    np.testing.assert_allclose(
                        transition.local_tensor(f, ops),
                        transition._operator_string_tensor(f, ops), atol=1e-12, rtol=0)
        self.assertEqual(count, [4, 2])


if __name__ == "__main__":
    unittest.main()
