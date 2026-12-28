"""Molecular absorption, breakup and line emission in dilute and dense gas."""

import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose

from rincewind.radhydro import h2_rates as rates, rotation
from rincewind.radiation.atoms import EV


class H2RateTests(unittest.TestCase):
    def test_photoionization(self):
        # Yan et al. Table 7, including a point far from the Lyman edge.
        sigma = rates.euv(EV*np.array([100., 200., 300.]))
        assert_allclose(sigma/1.e-18, [.04762, .00617, .00174], rtol=.001)
        assert_allclose(rates.euv(EV*np.array([12., 13.6, 15.39])), 0.)
        self.assertGreater(rates.euv(15.5*EV), 0.)
        assert_allclose(rates.euv(17.425*EV), 1.01e-17)
        self.assertTrue(np.all(rates.euv(EV*np.geomspace(15.41, 5.e4, 500)) > 0.))

    def test_breakup_at_critical_densities(self):
        # At the critical density k is the geometric mean of the limits.
        T = 1.e4
        low = 6.67e-10*np.exp(-7.3593)
        high = 3.52e-9*np.exp(-4.39)
        n = np.array([1.e-8, 1.e3, 1.e14])
        k = jax.jit(rates.collisions)(T, n, 0., 0., 0.)/n
        assert_allclose(k, [low, np.sqrt(low*high), high])
        n2 = .5*10.**4.845  # critical number of molecules per cm³
        low2 = 5.996e-30*T**4.1881*np.exp(-5.46574)/1.06761**5.6881
        high2 = 1.3e-9*np.exp(-5.33)
        assert_allclose(rates.collisions(T, 0., 0., 0., n2), n2*np.sqrt(low2*high2))

    def test_shocked_ionized_gas(self):
        rate = rates.collisions(np.array([10., 1.e5, 1.e7]), 0., 1., 1., 0.)
        assert_allclose(rate[0], 0.)
        assert_allclose(rate[1:], 4.49e-9*1.e5**.11*np.exp(-1.01858))

    def test_dilute_cooling(self):
        # At 1000 K each log-polynomial reduces to its constant term.
        n = 1.e-7
        q = jax.jit(rates.cooling)(1.e3, *(n*np.eye(5)))
        assert_allclose(q/n, 10.**np.array([-24.311209, -22.089523, -22.921189,
                                            -23.962112, -23.689237]))
        self.assertEqual(float(rates.cooling(100., 0., 0., 0., 0.)), 0.)

    def test_dense_cooling(self):
        T = np.array([20., 100., 260.])
        q = rates.cooling(T, 0., 0., 0., 1.e12)
        assert_allclose(q, rotation.thermal(T, ortho=.75).cooling, rtol=.002)
        # Very fast breakups at high density must not raise the line power.
        assert_allclose(rates.cooling(1.e4, 1.e13, 0., 0., 0.), 10.**-18.2571698)
