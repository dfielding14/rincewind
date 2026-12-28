"""Thermal mode checks for an interface with a variable cold surface."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.shear import layers


class ThermalResponse(unittest.TestCase):
    def test_surface_heat_can_stabilize_a_reversal(self):
        f, = layers([0., .3], 1., 1., cold=0., hot=.03, slip=np.sqrt(1.94),
                    to_cloud=.3, stability=True)
        self.assertGreater(f.maximum, .03)
        self.assertEqual(f.stability.fixed, 0)
        assert_allclose(f.stability.critical, -1.)
        self.assertIs(f.stability.real_growth(0.), False)
        with self.assertRaises(ValueError):
            f.stability.thermal_count(-1.)

    def test_criterion_against_exact_modes(self):
        # The exact enthalpy is a*(1 - cos(w*Y)). Hence R_e = -w².
        # The fixed modes have frequencies n*pi. A free end gives
        # (n-1/2)*pi. Only the frequencies below w grow.
        d = .03
        for w in (1., 2., 3.6, 5.):
            a = d/(1.-np.cos(w))
            start = 2.*(1.-d)+a*w*w
            h = np.unique([0., d, start/(w*w), 3.])
            loss = np.maximum(start-w*w*h, 0.)
            fs = layers(h, 1.-.1*h, loss, cold=0., hot=d,
                        slip=np.sqrt(2.*(1.-d)), stability=True)
            front = min(fs, key=lambda f: abs(f.time/f.hot_density-1.))
            test = front.stability
            assert_allclose(test.critical, -w/np.tan(w), rtol=1.e-8)
            self.assertEqual(test.fixed, int(w/np.pi))
            self.assertEqual(test.thermal_count(0.), int(w/np.pi+.5))
            self.assertIs(test.real_growth(), w > np.pi)
            if test.critical > 0.:
                self.assertIsNone(test.real_growth(test.critical))
                self.assertEqual(test.thermal_count(.99*test.critical), test.fixed+1)
                self.assertEqual(test.thermal_count(1.01*test.critical), test.fixed)

    def test_increasing_density_invalidates_the_real_rate_bound(self):
        front, = layers([0., 1.], [1., 2.], 1., cold=0., hot=1., slip=0., stability=True)
        self.assertEqual(front.stability.fixed, 0)
        self.assertIsNone(front.stability.real_growth())

    def test_nearly_equal_heat_and_loss_at_the_cloud(self):
        # E rises exponentially only near the wind. Its initial
        # acceleration is of order 1e-11, the difference of two O(1) terms.
        k, w = .6, 32.
        h = np.array([0., .004, .4, 1.])
        loss = 2.*k + w*w*(h + (1.-k)/(np.cosh(w)-1.))
        front, = layers(h, 1., loss, cold=0., hot=1.-k,
                        slip=np.sqrt(2.*k), stability=True)
        self.assertEqual(front.stability.fixed, 0)
        assert_allclose(front.stability.critical, -w/np.tanh(w), rtol=1.e-8)
