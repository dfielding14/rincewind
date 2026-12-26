"""Finite-scale Rayleigh–Taylor growth on a graded moving grid."""
import unittest

import jax
import numpy as np

from rincewind.physics import GAMMA
from rincewind.turbulence import Turbulence, growth_rate


rate = jax.jit(growth_rate, static_argnums=5)


class FilteredRT(unittest.TestCase):
    def setUp(self):
        self.f = .01
        self.model = Turbulence(rt_scale=self.f, seed=0.)

    def test_exact_log_linear_fields_on_disconnected_intervals(self):
        s = .2*np.linspace(-1., 1., 63)**3
        r = 1.7*np.exp(s)
        rho, p = 1.+2*s, 3.-3*s
        active = np.ones(r.size, bool)
        active[[18, 20, 49]] = False
        X = np.zeros_like(s)
        q = rate(rho, p, X, r, active, self.model)
        # Flat continuation at either endpoint gives these exact slopes,
        # even on a graded mesh and for an isolated eligible cell.
        exact = np.zeros_like(s)
        for lo, hi in ((0, 18), (19, 20), (21, 49), (50, 63)):
            i = slice(lo, hi)
            inner = -np.expm1((s[lo]-s[i])/self.f)
            outer = -np.expm1((s[i]-s[hi-1])/self.f)
            mean = rho[i] + self.f*(outer-inner)
            exact[i] = np.sqrt(6.)*.5*(inner+outer)/(r[i]*mean)
        np.testing.assert_allclose(q, exact, rtol=1.e-12)
        # Even enormous contrasts across a veto cannot influence the layer.
        p[:21] *= 1.e12
        rho[:21] *= 1.e-12
        np.testing.assert_array_equal(rate(rho, p, X, r, active, self.model)[21:], q[21:])

    def test_sharpening_contact_at_fixed_acceleration(self):
        f, rc, g = self.f, 2., .5
        atwood = (4.-1.)/(4.+1.)
        limit = np.sqrt(g*atwood/(f*rc))
        previous = 0.
        local = []
        for t in (.1, .05, .025, .0125):
            # Log-linear density ramp of half-width t*f. Pressure has
            # dP/dln(r) = -g*rc*rho_side on either side of the contact.
            s = f*np.array([-40., -2., -t, 0., t, 2., 40.])
            r = rc*np.exp(s)
            rho = np.array([1., 1., 1., 2.5, 4., 4., 4.])
            p = 5.-g*rc*rho*s
            args = rho, p, np.zeros_like(s), r, np.ones_like(s, bool)
            q = rate(*args, self.model)[3]
            local.append(rate(*args, Turbulence(seed=0.))[3])
            exact = limit*np.sqrt(-np.expm1(-t)/t)
            np.testing.assert_allclose(q, exact, rtol=1.e-12)
            self.assertTrue(previous < q < limit)
            previous = q
        self.assertGreater(q, .996*limit)
        np.testing.assert_allclose(local[-1]/local[0], np.sqrt(8.), rtol=2.e-4)

    def test_shrinking_one_cell_pressure_deficit(self):
        rho = np.array([1., 1., 2., 1., 1.])
        p, X, active = 4.-rho, np.zeros(5), np.ones(5, bool)
        local = Turbulence(seed=0.)
        filtered_peak, local_peak = [], []
        for t in (.02, .01):
            r = np.exp(self.f*np.array([-5., -t, 0., t, 5.]))
            q = rate(rho, p, X, r, active, self.model)
            slope = np.expm1(-t)**2/(2*t*self.f)
            np.testing.assert_allclose(q[1], slope/(r[1]*(1.+self.f*slope)), rtol=1.e-11)
            filtered_peak.append(np.max(q))
            local_peak.append(np.max(rate(rho, p, X, r, active, local)))
        self.assertLess(filtered_peak[1], .51*filtered_peak[0])
        self.assertGreater(local_peak[1], 1.99*local_peak[0])

    def test_sign_roundoff_and_acoustic_cap(self):
        r = np.geomspace(1., 1.1, 32)
        rho = np.repeat([1., 8.], 16)
        X, active = np.full_like(r, .09), np.ones_like(r, bool)
        almost_flat = np.where(rho == 1., 1., np.nextafter(1., 0.))
        for p in (rho, almost_flat):
            np.testing.assert_array_equal(rate(rho, p, X, r, active, self.model), 0.)
        p = 9.-rho
        q = rate(rho, p, X, r, active, self.model)
        cap = np.sqrt(GAMMA*p/rho)/(r*np.sqrt(X))
        self.assertTrue(np.all(q <= (1.+1.e-14)*cap))
        np.testing.assert_allclose(q[15:17], cap[15:17])
        np.testing.assert_array_equal(rate(rho, p, X, r, ~active, self.model), 0.)
