"""Optimal release of a finite supply of nonthermal energy."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.cooling_bounds import cooling_times


class CoolingBounds(unittest.TestCase):
    def test_interior_power_maximum(self):
        # For isotropic motions the relevant product is E*(4-E).
        # It peaks between the two energy knots, at E = 2.
        q = cooling_times([1., 3.], [3., 1.], mixed=1., total=3., goal=2.25)
        assert_allclose(q, [np.log(1.75), .75/3., (9.-2.25**2)/8., 1.])

    def test_a_pulse_can_block_cooling(self):
        e, r = [1., 2., 3., 4.], [1., 3., 0., 0.]
        q = cooling_times(e, r, mixed=1.5, total=4., goal=1.)
        self.assertTrue(np.isinf(q.pulse))
        self.assertEqual(q.plateau, 2.)
        assert_allclose(q.shear, .5*np.log(3.)+2./3.)
        self.assertGreater(q.isotropic, q.shear)
        q = cooling_times(e, r, mixed=3.5, total=4., goal=1.)
        self.assertTrue(np.isinf(q[:3]).all() and np.isnan(q.plateau))

    def test_pure_thermal_cooling(self):
        q = cooling_times([1., 4.], [5., 5.], mixed=4., total=4., goal=1.)
        assert_allclose(q[:3], .6)
        q = cooling_times([1., 4.], [0., 0.], mixed=1., total=4., goal=4.)
        assert_allclose(q[:3], 0.)

    def test_small_requested_loss(self):
        end = np.nextafter(3., 1.)
        q = cooling_times([1., 3.], [3., 1.], mixed=1., total=3., goal=end)
        assert_allclose(q.shear, (3.-end)/3.)
        assert_allclose(q.isotropic, (3.-end)*(3.+end)/8.)

    def test_all_heating_and_cooling_sequences_on_a_lattice(self):
        rng = np.random.default_rng(143)
        e = np.arange(1., 32.)
        for _ in range(50):
            r = rng.uniform(.01, 2., len(e))
            mixed, goal = rng.integers(0, len(e)-1, 2)
            q = cooling_times(e, r, mixed=e[mixed], total=e[-1], goal=e[goal])
            # Free upward jumps can immediately reach any higher knot.
            t = np.where(e >= e[mixed], 0., np.inf)
            dt = np.diff(np.log(r))/np.diff(r)
            for k in range(len(e)-1, goal, -1):
                # Either cool by one unit or release that much stored heat.
                cool, hold = t[1:]+dt[:k], t[:-1]+1./r[:k]
                t = np.minimum.accumulate(np.minimum(cool, hold))
            assert_allclose(q.shear, t.min(), rtol=2.e-12)
            self.assertLessEqual(q.isotropic, q.pulse*(1.+2.e-12))
            self.assertGreaterEqual(q.isotropic, q.shear)

    def test_units_and_ionization_storage(self):
        e = np.array([1., 2., 5.])
        r = np.array([1.1, 2., 0.4])
        v = np.array([.3, .5, 1.4])
        q = cooling_times(e, r, mixed=2.2, total=4.8, goal=1.1, theta=v)
        t = cooling_times(1.e12*e, r, mixed=2.2e12, total=4.8e12, goal=1.1e12,
                          theta=1.e12*v)
        assert_allclose(np.asarray(t)*1.e-12, q)
        for a, b, c in ((e, -r, v), (e, r, e), (e[::-1], r, v), (e, r[1:], v)):
            with self.assertRaises(ValueError):
                cooling_times(a, b, mixed=2., total=3., goal=1., theta=c)
