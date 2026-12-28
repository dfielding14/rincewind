"""Startup, cooling and the steady limit of a fixed column of cloud gas."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind._formation import evolve


def slab(ages, loss=.8, **options):
    def gas(y, e):
        unit = np.ones_like(y)
        return 1.+e, unit, unit, loss*unit

    parameters = dict(rate=1., mass=1., energy=1., slip=-np.sqrt(.7), flux=.01,
                      hot_density=1., time=2., marker=.1, cells=64, step=.02, supply=None)
    return tuple(evolve(ages, gas, **(parameters | options)))


class FormationTest(unittest.TestCase):
    def test_constant_loss_and_steady_profile(self):
        early, late = slab([.01, 9.])
        self.assertGreater(early.rates["light"], early.rates["captured"])
        self.assertLess(early.rates["light"], .8)

        # The exact steady Y(m) = 1-sqrt(1-m) has mean 1/3.
        assert_allclose(late.rates["captured"], 1., atol=.002)
        assert_allclose(late.rates["heat"], .2, atol=.002)
        assert_allclose(late.light.sum(), .8, rtol=1.e-12)
        assert_allclose(late.mass @ late.origin, .1+.9/3., atol=.001)
        assert_allclose(late.mass @ late.velocity, -np.sqrt(.7)/3., atol=.001)
        for q in (early, late):
            assert_allclose(q.mass @ q.origin + q.totals["captured"], q.age)
            assert_allclose(q.mass @ q.energy + q.totals["heat"] + q.totals["light"], q.age)
            self.assertLess(q.checks["budget"], 1.e-10)

    def test_pulse_without_losses(self):
        def supply(t):
            return t/.2 if t <= .2 else 0.

        peak, end = slab([.2, 1.], loss=0., supply=supply)
        for q in (peak, end):
            assert_allclose(q.totals["incoming"], .1)
            assert_allclose(q.light, 0.)
            assert_allclose(q.velocity, -np.sqrt(.7)*q.energy)
            self.assertTrue(np.all(q.energy <= q.origin+1.e-12))
        self.assertEqual(end.rates["incoming"], 0.)
        self.assertEqual(end.rates["captured"], 0.)
        self.assertGreater(end.rates["heat"], 0.)

    def test_almost_pure_wind_keeps_finite_current(self):
        q, = slab([80.], marker=1.)
        assert_allclose(q.origin, 1., atol=1.e-12)
        self.assertLess(q.checks["origin"], 1.e-8)

    def test_braking_outside_the_layer(self):
        q, = slab([.05], entry=.3)
        used = sum(q.totals[k] for k in ("heat", "light", "external"))
        assert_allclose(used+q.mass @ q.energy, q.age)
        assert_allclose(q.totals["external"], .7*.35*q.age*q.checks["entry_fraction"])
        self.assertGreater(q.totals["external"], 0.)

    def test_rapid_mixing_saturates_the_delivery_limit(self):
        options = dict(step=.005, cells=24)
        slow, = slab([.1], **options)
        fast, = slab([.1], time=1000., **options)
        limit = fast.checks["delivery_limit"]
        assert_allclose(limit, .1/np.e, rtol=.003)
        self.assertLessEqual(fast.totals["captured"], limit)
        self.assertGreater(fast.totals["captured"], .98*limit)
        self.assertLess(slow.totals["captured"], .5*limit)

    def test_bad_inputs(self):
        for ages in [[0.], [1., 1.], [np.nan], []]:
            with self.assertRaises(ValueError):
                slab(ages)
        with self.assertRaises(ValueError):
            slab([1.], supply=lambda t: -1.)
