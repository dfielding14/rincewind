"""Radiative hydrogen capture, branching, and angular momentum redistribution."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.radiation import hydrogen as h


class Hydrogen(unittest.TestCase):
    def test_dipoles(self):
        sigma = h._cross_sections(1, np.array([1.e-10]))
        assert_allclose(sigma, 6.30e-18, rtol=.002)
        a1 = h._decays(1, np.array([2., 3.]))[0][:, 0]
        assert_allclose(a1, [6.265e8, 1.673e8], rtol=.001)
        a2 = h._decays(2, np.array([3.]))[0][0, 0]
        self.assertAlmostEqual(a2/(a1[1]+a2), .1183, places=4)

    def test_cold_capture(self):
        # Hummer (1994), Table 1 and Ledos et al. (2026), Table C.1.
        for mode, ref in [("A", [5.661, 4.159]), ("B", [5.789, 4.800])]:
            r = h.recombination(100., mode, shells=64)
            assert_allclose([r.captures[0], r.alpha_b], [1.646e-12, 6.973e-12],
                            rtol=.002)
            assert_allclose(1.e12*r.rates[:2], ref, rtol=.005)
            self.assertTrue(np.all(r.photons >= 0.))
            self.assertTrue(np.all(r.photons[:, 0] <= r.captures))
            self.assertTrue(np.all(r.photons[:, 1:].sum(1) <= r.captures*(1+1.e-12)))
            if mode == "B":
                assert_allclose(r.photons[2, 1], r.captures[2])
                assert_allclose(r.photons[2:5, 1:].sum(1), r.captures[2:5])

    def test_balmer_example(self):
        r = h.recombination(1.e4, shells=40)
        assert_allclose(r.alpha_b, 2.59e-13, rtol=.005)
        assert_allclose((r.rates*h.ENERGY)[1:3], [3.54e-25, 1.24e-25], rtol=.01)

    def test_tail_and_quadrature(self):
        a = h.recombination(50., shells=40, samples=24)
        b = h.recombination(50., shells=80, samples=48)
        assert_allclose(a.captures, b.captures[:40], rtol=1.e-6)
        assert_allclose(a.tail-b.tail, b.captures[40:].sum(), rtol=.02)
        self.assertGreater(a.tail, .1*a.alpha_b)
        assert_allclose(a.rates[1], b.rates[1], rtol=.02)
        self.assertLess(abs(a.rates[1]-b.rates[1]),
                        abs(a.photons[:, 1].sum()-b.photons[:, 1].sum()) / 5)

    def test_mixing(self):
        # At fixed n collisions redistribute probability, conserving
        # the sum of its sources over magnetic substates.
        n = 64
        w = 2*np.arange(n) + 1
        a = 1/w**2
        b = a[:, None] * (np.arange(n) % 2)[:, None]
        nodes, weights = np.polynomial.legendre.leggauss(40)
        up, down = h._mixing(n, 100*h.K_B, 1., a, nodes, weights)
        assert_allclose(w[:-1]*up, w[1:]*down)
        p = h._redistribute(a, b, up, down)
        assert_allclose((w*a)@p, w@b)
        p = h._redistribute(a, b, 1.e20*up, 1.e20*down)
        assert_allclose(p[:, 0], w@b[:, 0]/(w@a))
        r = h.recombination(100., protons=1., shells=80)
        self.assertTrue(.94 < r.rates[1]/4.80e-12 < .995)
        assert_allclose(r.photons[2:5, 1:].sum(1), r.captures[2:5])
        self.assertTrue(np.all(r.photons[:, 1:].sum(1) <= r.captures*(1+1.e-10)))

    def test_debye_limit(self):
        # Long lifetime. Compare the sum out of n=50, l=25 with the
        # small-x limit of Vrinceanu et al. (2019), Eq. 5 and Table 1.
        nodes, weights = np.polynomial.legendre.leggauss(40)
        up, down = h._mixing(50, 100*h.K_B, 1., np.full(50, 1.e-20), nodes, weights)
        assert_allclose(down[24]+up[25], 5.53e3, rtol=.02)
        fast, _ = h._mixing(50, 100*h.K_B, 1., np.full(50, 1.e8), nodes, weights)
        self.assertLess(fast[25], .01*up[25])

    def test_validation(self):
        for kw in (dict(case="C"), dict(shells=3), dict(samples=12.5),
                   dict(protons=-1), dict(protons=np.inf)):
            with self.assertRaises(ValueError):
                h.recombination(100., **kw)
        for t in (np.nan, 0., 1.e6, [10., 100.]):
            with self.assertRaises(ValueError):
                h.recombination(t)
