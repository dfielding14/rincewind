"""Isobaric travel times and the heat released before escape."""

import unittest

import jax
import numpy as np
from scipy.integrate import quad

from rincewind.cloud_cooling import released_fraction
from rincewind.cloud_laws import isobaric_time
from rincewind.physics import GAMMA, Cooling


CP = GAMMA/(GAMMA-1)


class CoolingPath(unittest.TestCase):
    table = Cooling([1., 2., 4., 8., 16.], [1., 2., 8., 4., 4.])

    def test_logarithmic_limit(self):
        for exponent in (2., 2.+1.e-12, 2.-1.e-12):
            cool = Cooling.power_law(1., exponent, 1.)
            value = isobaric_time(2., 20., 3., cool)
            np.testing.assert_allclose(value, CP*np.log(10.)/3., rtol=3.e-12)

    def test_breaks_broadcast_and_extrapolation(self):
        def primitive(T):
            return (np.clip(T, 1., 2.)-1. + 2.*np.log(np.clip(T, 2., 4.)/2.)
                    + (np.clip(T, 4., 8.)**3-4.**3)/96.
                    + (np.maximum(T, 8.)**2-8.**2)/8.)
        lo = np.array([[1., 1.5, 2.], [3., 4., 20.]])
        hi = np.array([4., 9., 32.])
        p = np.array([1., 2., 3.])
        calc = jax.jit(lambda low, high, pressure: isobaric_time(low, high, pressure, self.table))
        np.testing.assert_allclose(calc(lo, hi, p), CP*(primitive(hi)-primitive(lo))/p, rtol=2.e-14)

    def test_narrow_intervals_on_and_between_knots(self):
        mid = np.array([1.5, 4., 6., 100.])
        lo, hi = np.nextafter(mid, 0.), np.nextafter(mid, np.inf)
        local = CP*(hi-lo)*mid/self.table.rate_at(mid, np)
        np.testing.assert_allclose(isobaric_time(lo, hi, 1., self.table), local, rtol=2.e-14)

    def test_cutoff_and_empty_path(self):
        lo = np.array([.5, 1.-2.e-10, 1.-1.e-11, 2., 3.])
        np.testing.assert_array_equal(isobaric_time(lo, 2., 1., self.table), [np.inf, np.inf, CP, 0., 0.])
        np.testing.assert_array_equal(isobaric_time(lo, 2., 1., None), np.full_like(lo, np.inf))

    def test_slow_segment_outside_interval(self):
        # A very long time near the cutoff must not erase the small integral
        # across several later knots when subtracting cumulative times.
        table = Cooling([.1, 1., 2., 3., 5., 7.], [1.e-30, 1., 1., 1., 1., 1.])
        calc = jax.jit(lambda x: isobaric_time(x, 6., 1., table))
        low = np.array([1.5, 2.5])
        np.testing.assert_allclose(calc(low), CP*(6.**2-low**2)/2., rtol=1.e-14)


class ReleasedEnthalpy(unittest.TestCase):
    def test_linear_time_and_partial_path(self):
        cool = Cooling.power_law(1., 1., 1.)
        low = np.array([.25, 1., np.nextafter(2., 0.)])
        span = 2.-np.maximum(low, 1.)
        q = np.geomspace(1.e-12, 1.e12, 13)[:, None]
        for fixed in (False, True):
            calc = jax.jit(lambda e: released_fraction(low, 2., CP, cool, e, fixed))
            value = calc(q/span)
            expected = (-np.expm1(-q) if fixed else np.log1p(q))/q
            np.testing.assert_allclose(value, expected*span/(2.-low), rtol=2.e-12)
            np.testing.assert_allclose(calc(0.), span/(2.-low))
            # The mean travel time on [1, 2] is 1/2.
            derivative = jax.grad(lambda e: calc(e)[1])
            self.assertAlmostEqual(float(derivative(0.)), -.5)

    def test_logarithmic_time(self):
        # For Lambda=T², P=CP and a fixed travel time, p(T)=(T/high)^escape.
        cool = Cooling.power_law(1., 2., 1.)
        e = np.geomspace(.01, 1.e8, 21)
        expected = (1.-.01**(1.+e))/(.99*(1.+e))
        value = released_fraction(1., 100., CP, cool, e, True)
        np.testing.assert_allclose(value, expected, rtol=2.e-4)

    def test_piecewise_time(self):
        # Lambda=T below 2 and 2 above. The final slope extends beyond 4.
        cool = Cooling([1., 2., 4.], [1., 2., 2.])
        def time(T):
            return (6.**2-max(T, 2.)**2)/4.+max(2.-T, 0.)
        for fixed in (False, True):
            p = lambda t: np.exp(-t) if fixed else 1./(1.+t)
            e = np.array([.01, .1, 1., 10.])
            expected = [quad(lambda T: p(a*time(T)), 1., 6., points=[2.])[0]/5. for a in e]
            value = released_fraction(1., 6., CP, cool, e, fixed)
            np.testing.assert_allclose(value, expected, rtol=5.e-5)
            self.assertTrue(np.all((value >= p(e*time(1.))) & (value <= 1.)))

    def test_unavailable_and_empty_intervals(self):
        low = np.array([.2, 1., 4.])
        high = np.array([.9, 1., 3.])
        cool = Cooling.power_law(1., 1., 1.)
        np.testing.assert_array_equal(released_fraction(low, high, CP, cool, 0.), 0.)
        np.testing.assert_array_equal(released_fraction(low, 8., CP, None, 1.), 0.)
