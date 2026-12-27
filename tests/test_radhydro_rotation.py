"""Thermodynamics and the first two H₂ quadrupole lines."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.radhydro import rotation
from rincewind.radiation.atoms import EV, K_B


class RotationTests(unittest.TestCase):
    def test_cold_binding(self):
        assert_allclose(rotation.D0/EV, 4.47807, rtol=2.e-6)
        q = rotation.thermal(.1, [0., .75, 1.])
        assert_allclose(q.energy/K_B, 170.48*q.ortho, rtol=5.e-5)
        assert_allclose(q.cooling, 0., atol=0.)
        assert_allclose(q.capacity, 0., atol=0.)
        self.assertEqual(rotation.thermal(.1).energy, 0.)

    def test_first_lines(self):
        # At 40 K only S(0) and S(1) contribute appreciably in each ladder.
        photons = rotation.HC/(1.e-4*np.array([28.218844, 17.034846]))
        ratios = np.array([5., 7./3.])*np.exp(-photons/(40.*K_B))
        power = photons*np.array([2.943e-11, 4.761e-10])*ratios/(1.+ratios)
        assert_allclose(rotation.thermal(40., [0., 1.]).cooling, power, rtol=1.e-6)
        r = 9.*np.exp(-rotation.ENERGY[1]/(40.*K_B))*(1.+ratios[1])/(1.+ratios[0])
        assert_allclose(rotation.thermal(40.).ortho, r/(1.+r), rtol=1.e-8)

    def test_heat_of_spin_conversion(self):
        T = np.array([50., 100., 250.])
        free = rotation.thermal(T)
        frozen = rotation.thermal(T, free.ortho)
        assert_allclose(frozen.energy, free.energy)
        assert_allclose(frozen.cooling, free.cooling)
        self.assertGreater(free.capacity[0]-frozen.capacity[0], K_B)
        for ortho in (None, free.ortho):
            lo = rotation.thermal(T-.001, ortho)
            hi = rotation.thermal(T+.001, ortho)
            assert_allclose((hi.energy-lo.energy)/.002, rotation.thermal(T, ortho).capacity)

    def test_invalid(self):
        for T, ortho in ((0., None), (np.nan, 0.), (20., -1.), (20., 1.01)):
            with self.assertRaises(ValueError):
                rotation.thermal(T, ortho)
