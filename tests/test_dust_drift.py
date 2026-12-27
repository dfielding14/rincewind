"""Grain drag and erosion in a Maxwellian gas with prescribed drift."""

import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from dust_inputs import plasma
from rincewind import dust
from rincewind.dust import drift
from rincewind.radiation.atoms import K_B, M_H


class Drift(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        net = plasma()
        zero = np.zeros((1, 2, len(net.photon)))
        table = dust.Optics(np.array([1.e-5]), zero, zero, zero)
        cls.model = dust.mixture(net, optics=table, sizes=1)

    def test_drag_limits(self):
        a, rho, n, T = 1.e-5, 3., 1.e3, 1000.
        mean = np.sqrt(8.*K_B*T/(np.pi*M_H))
        slow = rho*a/(n*M_H*mean*1.2)
        drag = jax.jit(drift.stopping_time)
        assert_allclose(drag(a, rho, n, T, nHe=.1*n), slow, rtol=2.e-15)
        w = np.array([1., -1.])*1.e8
        fast = (4./3.)*rho*a/(n*M_H*1.4*abs(w))
        assert_allclose(drag(a, rho, n, 0., w, nHe=.1*n), fast, rtol=2.e-15)
        self.assertTrue(np.isinf(drag(a, rho, 0., T, nHe=0.)))
        self.assertLess(float(drag(a, rho, n, T, nHe=.1*n, ne=n)), slow)

    def test_cold_projectile_thresholds(self):
        m = self.model
        speed = np.array([30., 50., 70., 100.])[:, None]*1.e5
        H = drift.sputtering(m, 1., 0., speed, nHe=0.)
        both = drift.sputtering(m, 1., 0., speed, nHe=1./12.)
        assert_array_equal(both[0], 0.)
        assert_array_equal(H[:2], 0.)
        assert_array_equal(H[2] > 0., [True, False])
        self.assertTrue(np.all(both[1:] > 0.))
        # Approaching zero gas temperature recovers the beam limit.
        near = drift.sputtering(m, 1., .01, speed, nHe=1./12.)
        assert_allclose(near, both, rtol=3.e-6)

    def test_signed_correction(self):
        m = self.model
        T = np.array([1.e6, 4.e6, 3.e7])
        w = np.array([400., 800., 1500.])[:, None]*1.e5
        fn = jax.jit(drift.sputtering)
        rest = jax.jit(dust.sputtering)(m, 1., T)
        assert_array_equal(fn(m, 1., T, 0., nHe=1./12.), rest)
        # Independent 128-point integration of Nozawa et al. Eq. 21.
        extra = 1.e-18*np.array([[1.81381302, 6.16165665],
                                 [.92777612, 4.93849439],
                                 [-.37933855, -.20619521]])
        moving = fn(m, 1., T, w, nHe=1./12.)
        assert_allclose(moving-rest, extra, rtol=1.e-6)
        assert_array_equal(fn(m, 1., T, -w, nHe=1./12.), moving)
        # Supply one slip per material, different multipliers and twice the gas.
        mixed = m._replace(sputter=np.array([.5, 3.]))
        by_size = np.column_stack((w, 0.*w))
        result = fn(mixed, 2., T, by_size, nHe=1./6.)
        assert_allclose(result[:, 0], moving[:, 0])
        assert_allclose(result[:, 1], 6.*rest[:, 1])
        assert_array_equal(fn(m, 0., T, w, nHe=0.), 0.)

    def test_slowing_with_erosion(self):
        # Logarithmic speed makes the shrinking-radius solution separable.
        m = self.model
        a, n, T = 1.e-5, .0639, 4.66e6
        u = np.linspace(0., np.log(10.), 129)
        w = 897.e5*np.exp(-u[:, None])
        t = drift.stopping_time(a, m.density, n, T, w, nHe=n/12., ne=7*n/6.)
        rate = drift.sputtering(m, n, T, w, nHe=n/12.)

        def integrate(y):
            return np.cumsum(.5*u[1]*(y[:-1] + y[1:]), axis=0)

        ratio = np.vstack((np.ones(2), np.exp(-integrate(t*rate/a))))
        elapsed = integrate(t*ratio)[-1]
        lag = integrate(w*t*ratio)[-1]
        assert_allclose(elapsed/3.15576e10, [280., 362.], rtol=.004)
        assert_allclose(lag/3.08568e18, [87., 123.], rtol=.01)
        assert_allclose(1.-ratio[-1]**3, [.316, .865], atol=.001)


if __name__ == "__main__":
    unittest.main()
