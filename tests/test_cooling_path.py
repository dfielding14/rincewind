"""Isobaric travel times for exactly integrable cooling curves."""

import unittest

import jax
import numpy as np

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
