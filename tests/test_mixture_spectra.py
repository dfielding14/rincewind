"""Check both motions and emitted light when selecting mixture velocities."""

import unittest
import numpy as np
from numpy.testing import assert_allclose

from rincewind.cloud_ratios import MixingRatios


def motion(donors, f):
    h = np.outer(donors.hot, f)
    c = np.outer(donors.cold, 1.-np.asarray(f))
    return h+c, h/(h+c)


class TestSelection(unittest.TestCase):
    def test_two_lines_and_two_winds(self):
        d = MixingRatios.lognormal(1.6, 160, stretch=1.8)
        f = [.012, .42]
        m, x = motion(d, f)
        L = np.exp(-((np.log(x)-np.log(f))/.3)**2)
        # Four mechanical and four independent spectral constraints.
        few, idx = d.compress_for_lines(8, hot_fraction=f, emission=L)
        self.assertLessEqual(len(idx), 8)
        a, u = motion(few, f)
        assert_allclose(u, x[idx], rtol=2.e-12)
        for y in [x**2, x*(1.-x), L, L*x]:
            assert_allclose(np.sum(m*y, 0), np.sum(a*y[idx], 0), rtol=2.e-11)
        a, u = motion(few, .19)
        # Donor masses and radial momentum are exact even in a third wind.
        assert_allclose(a.sum(), 1.)
        assert_allclose((a*u).sum(), .19)

    def test_more_lines_than_streams(self):
        d = MixingRatios.lognormal(1.3, 97)
        m, x = motion(d, .03)
        L = np.exp(-((np.log(x)-np.linspace(-4., -2., 9))/.5)**2)
        L *= np.logspace(-18, 30, 9)
        few, i = d.compress_for_lines(12, hot_fraction=.03, emission=L)
        a, v = motion(few, .03)
        self.assertLessEqual(len(i), 12)
        assert_allclose((a*v*v).sum(), (m*x*x).sum(), rtol=1.e-12)
        assert_allclose(a.T@L[i], m.T@L, rtol=.03)

    def test_no_light_and_pure_donors(self):
        d = MixingRatios((0., .5, .25, .25), (.2, .8, 0., 0.))
        m, v = motion(d, .1)
        few, idx = d.compress_for_lines(3, hot_fraction=.1, emission=np.zeros(4))
        a, u = motion(few, .1)
        self.assertEqual(len(idx), 3)
        assert_allclose(u, v[idx])
        assert_allclose((m*v*v).sum(), (a*u*u).sum())
        d = MixingRatios.lognormal(0., 10)
        few, idx = d.compress_for_lines(2, hot_fraction=.3, emission=np.ones(10))
        self.assertEqual(len(idx), 1)
        self.assertEqual(few, MixingRatios())

    def test_rare_bright_source(self):
        weights = (1.e-24, .25, .75)
        d = MixingRatios(weights, weights)
        light = np.array([1.e24, 0., 0.])
        few, i = d.compress_for_lines(2, hot_fraction=.1, emission=light)
        assert_allclose(few.hot @ light[i], 1., rtol=1.e-10)

    def test_rare_momentum_exchange(self):
        q = 2.e-15
        a = .5*(1.-q)
        d = MixingRatios((a, a, q, 0., 0.), (0., 0., q, a, a))
        light = [0., 2., 1., 0., 2.]
        with self.assertRaises(ValueError):
            d.compress_for_lines(2, hot_fraction=.01, emission=light)
        few, _ = d.compress_for_lines(3, hot_fraction=.01, emission=light)
        mass, v = motion(few, .01)
        assert_allclose((mass*v*(1.-v)).sum(), q*.01*.99, rtol=1.e-10)

    def test_column_order(self):
        d = MixingRatios.lognormal(1.5, 121)
        f = np.array([.02, .13, .6])
        _, x = motion(d, f)
        light = 1./(1.+100.*(x/f-1.)**2)

        def flux(order):
            few, i = d.compress_for_lines(7, hot_fraction=f[order], emission=light[:, order])
            mass, _ = motion(few, f)
            return (mass*light[i]).sum(0)

        assert_allclose(flux([0, 1, 2]), flux([2, 1, 0]), rtol=1.e-9)

    def test_request(self):
        d = MixingRatios.lognormal(1., 9)
        self.assertIs(d.compress_for_lines(9, hot_fraction=.3, emission=np.zeros(9))[0], d)
        for n in (0, 2, 10):
            with self.assertRaises(ValueError):
                d.compress_for_lines(n, hot_fraction=.3, emission=np.zeros(9))
        for bad in [1., [-1.]*9, [np.inf]*9, np.ones(8), np.zeros((9, 0))]:
            with self.assertRaises(ValueError):
                d.compress_for_lines(5, hot_fraction=.3, emission=bad)
        for f in (1., 0., np.nan, [.1, .3]):
            with self.assertRaises(ValueError):
                d.compress_for_lines(5, hot_fraction=f, emission=np.zeros(9))


if __name__ == "__main__":
    unittest.main()
