"""Passive axial dispersions on prescribed paths."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.cloud_moments import CloudEnsemble
from rincewind.cloud_spread import CloudSpread


class SpreadTests(unittest.TestCase):
    def test_changing_donors_and_energy(self):
        q = CloudSpread.sphere(2., retained=.9)
        e = CloudEnsemble.uniform(1., 3., labels=(.9, .1))
        for U, a, variance in [(12., .2, .01), (-5., .5, .24),
                               (2., 0., 0.), (-1., 1., 0.)]:
            tau = .3
            slip = (U-e.mean[-1])*np.exp(-tau/2.)
            q, cost = q.advance(1., slip, tau, a, variance=variance)
            added = e.mass*np.expm1(tau)
            _, shared = e.capture(added, U, 0., labels=(0., 1.))
            after, heat = e.capture(added, U, a, variance=variance, labels=(0., 1.))
            assert_allclose(cost*e.mass, shared-heat, atol=1.e-13)
            e = after
            assert_allclose(q.retained, e.mean[0])
            for label, p in [(None, q.total), (0, q.original), (1, q.acquired)]:
                line = e.line(label)
                assert_allclose([e.mean[-1]+p.v, p.var_v],
                                [line.velocity, line.sigma**2], atol=1.e-13)
                self.assertGreaterEqual(p.var_x*p.var_v-p.cov_xv**2, -1.e-12)
            assert_allclose([q.total.x, q.total.v], 0., atol=1.e-13)

    def test_first_pickup_and_shear(self):
        # The first acquired gas sees the distribution of X per incident gram.
        q = CloudSpread.sphere([1., 2.])
        w = np.array([[1.], [-1.], [0.]])
        a, variance, shear = .2, .03, 2.
        p, _ = q.advance(1.e-20, w, 1., a, variance=variance, shear=shear)
        assert_allclose(p.acquired_fraction, 1.e-20)
        var = variance*w**2 + (a*a+variance)*shear**2*q.total.var_x
        assert_allclose(p.acquired.v, np.broadcast_to(a*w, var.shape))
        assert_allclose(p.acquired.var_v, var)
        assert_allclose(p.total.v, 0., atol=1.e-34)
        p, cost = q.advance(.1, 0., 1., a)
        assert_allclose(cost, 0.)
        assert_allclose(p.total.var_v, 0.)

    def test_trace_population(self):
        q = CloudSpread.sphere(0.)
        h, a = 1.e-20, .5
        p, _ = q.advance(h, 1., 1., a)
        assert_allclose(p.acquired.var_v, .5*a*(1.-a)**2*(2.-a)*h)
        # With X=1 the original gas stays still and the acquired gas
        # moves at the incident speed. Keep its tiny counterpart's variance.
        p, _ = q.advance(1., np.exp(-25.), 50., 1.)
        assert_allclose(p.total.var_v, np.exp(-50.))
        assert_allclose(p.acquired.var_v, 0.)

    def test_constant_wind(self):
        # Exact solution, including cumulative position displacements.
        a, variance, g, d, t = .35, .05, .6, .4, 3.
        def exact(k, j):
            def H(p):
                return -np.expm1(-p*t)/p
            w = np.exp(-k*t)
            I = H(k-j)-H(k)
            size = .2+2.*((H(k)-H(2*k-j))/(k-j)-(H(k)-H(2*k))/k)
            return np.array([size, w*I, w*w*np.expm1(j*t)])

        allgas = exact(g+d, g*a)
        old = exact(g+d-g*a, g*(a-a*a-variance))
        lag = -allgas[1:]*np.exp((g+d)*t)
        error = []
        for n in (20, 40, 80):
            q, h = CloudSpread.sphere(1.), t/n
            for i in range(n):
                slip = np.exp(-(g+d)*(i+.5)*h)
                q, _ = q.advance(h, slip, g, a, variance=variance, drag=d)
            assert_allclose(q.retained, np.exp(-g*t))
            delta = np.r_[q.total[2:]-allgas, q.original[2:]-old, q.original[:2]-lag]
            error.append(np.max(abs(delta)))
        self.assertLess(error[-1], 1.e-4)
        self.assertLess(error[1], .26*error[0])
        self.assertLess(error[2], .26*error[1])

    def test_restoring_gradient(self):
        q = CloudSpread.sphere(1.)
        for _ in range(100):
            q, cost = q.advance(.01, 1., 0., 0., tide=-1.)
        assert_allclose(cost, 0.)
        c, s = np.cos(1.), np.sin(1.)
        assert_allclose(q.total[2:], .2*np.array([c*c, -c*s, s*s]), rtol=4.e-5)
        assert_allclose(q.original, q.total)

    def test_inputs(self):
        for radius in (np.inf, -1.):
            with self.assertRaises(ValueError):
                CloudSpread.sphere(radius)
        with self.assertRaises(ValueError):
            CloudSpread.sphere(1., retained=1.1)
        q = CloudSpread.sphere(1.)
        p, cost = q.advance(0., 2., 3., .2, variance=.1)
        self.assertEqual(p, q)
        self.assertEqual(cost, 0.)
        q = CloudSpread.sphere(0.)
        for opts in [dict(variance=.3), dict(drag=-1.), dict(tide=np.nan)]:
            with self.assertRaises(ValueError):
                q.advance(1., 1., 1., .5, **opts)


if __name__ == "__main__":
    unittest.main()
