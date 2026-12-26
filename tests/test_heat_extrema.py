"""Flux clipping must respect the range of each connected layer."""
import unittest

import jax
import numpy as np

from rincewind.physics import Cooling, GAMMA
from rincewind.radial import centers, volumes
from rincewind.turbulence import Turbulence, exchange, mix


solve = jax.jit(exchange)


class HeatExtrema(unittest.TestCase):
    def test_contact_with_weak_link_at_cooling_cutoff(self):
        x = 1.+1.e-5*np.arange(5)
        T = np.array([1.08, 1., 1., 1.])
        X = np.array([.09, .0001, .0001, .09])
        rho, mass = 1./T, volumes(x)/T
        model = Turbulence(length_growth=1., entrainment=.4)
        curve = Cooling.power_law(3000., 0., 1.)
        step = jax.jit(mix, static_argnames=("model", "cooling"))
        final, _, H, _ = step(T, rho, np.zeros(4), X, mass, x, centers(x), 1.e-6,
                              model, L=np.full(4, .1), cooling=curve)
        # Independent clipping at face 2 used to cool cell 2 to 0.9929,
        # even though no gas radiates in this step and every change is <5%.
        self.assertGreater(H[1], 0.)
        self.assertGreaterEqual(final.min(), T.min())
        self.assertLessEqual(final.max(), T.max())
        self.assertLess(np.max(abs(final/T-1.)), .05)
        np.testing.assert_allclose(mass*(final-T)/(GAMMA-1), -np.diff(H), atol=1.e-19)

    def test_scalar_extrema_are_local_to_each_connected_interval(self):
        link = np.array([10., 10., 10., 0., 10., 10., 10.])
        cap = np.array([1., 1.e-5, 1., 0., 1., 1., 1.])
        mass = np.linspace(1., 2., 8)
        y = .04*np.array([1., 1., 1., 1., .8, .8, .8, 1.2])
        # Length has no fixed ceiling in the exchange solve. Variance has
        # a ceiling but can still leave the starting range of its layer.
        for maximum in (None, .09):
            _, control = solve(y, mass, link, cap, 1., maximum)
            self.assertNotEqual(control[6], 0.)  # Implicit transfer on a flat face.
            for jump in (-.003, .003):
                initial = y.copy()
                initial[0] += jump
                final, H = solve(initial, mass, link, cap, 1., maximum)
                self.assertGreaterEqual(final[:4].min(), initial[:4].min())
                self.assertLessEqual(final[:4].max(), initial[:4].max())
                self.assertGreater(H[1]*jump, 0.)
                self.assertTrue(np.all(abs(H[1:-1]) <= cap))
                np.testing.assert_array_equal(H[4:], control[4:])
                np.testing.assert_allclose(mass*(final-initial), -np.diff(H), atol=1.e-16)

    def test_clipping_within_extrema_preserves_other_transfers(self):
        y = np.array([1., 1., 1.1, 1.2])
        capacity, link = np.ones(4), np.ones(3)
        cap = np.ones(3)
        _, original = solve(y, capacity, link, cap, 1.)
        cap[1] = .9*abs(original[2])
        final, H = solve(y, capacity, link, cap, 1.)
        self.assertLess(H[1], 0.)  # The flat face still receives heat.
        self.assertGreater(final.min(), y.min())
        self.assertLess(final.max(), y.max())
        np.testing.assert_array_equal(H[1:-1], np.clip(original[1:-1], -cap, cap))
