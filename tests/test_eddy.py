"""Local X–L dynamics and shock exclusion on unequal spherical shells."""
import unittest

import jax
import numpy as np
from scipy.integrate import solve_ivp

from rincewind import eddy
from rincewind.physics import GAMMA
from rincewind.radial import centers, volumes
from rincewind.turbulence import Turbulence, diagnostics, mix


source = jax.jit(eddy.evolve)


class DynamicLength(unittest.TestCase):
    def test_drag_and_growth_through_cap(self):
        # c_s = 1, dL/dt = u, du/dt = -u^2/L. Then u L is constant
        # until L reaches .2 at t = .75. Thereafter 1/u grows linearly.
        model = Turbulence(length_growth=1., length_max=.2, decay=2.)
        for dt in (0., .1, .75, 1., 1.e5):
            with self.subTest(dt=dt):
                X, L = source(.04, .1, 1./GAMMA, 1., True, 0., dt, model)
                ell = min(.2, np.sqrt(.01+.04*dt))
                speed = 1./(ell/.02+max(0., dt-.75)/.2)
                np.testing.assert_allclose([X, L], [speed**2, ell], rtol=2.e-14)

    def test_seed_and_inactive_cells(self):
        model = Turbulence(length_growth=1.)
        X, L = source(np.array([0., 0., .04]), np.zeros(3), 1./GAMMA, 1.,
                      np.array([True, True, False]), np.array([0., 1.e8, 1.e8]), 10., model)
        self.assertEqual((X[0], L[0]), (0., 0.))
        self.assertGreater(X[1], 0.)
        self.assertLessEqual(X[1], model.max_mach**2)
        self.assertGreater(L[1], model.length_min)
        self.assertLessEqual(L[1], model.length_max)
        self.assertEqual(L[2], 0.)
        np.testing.assert_allclose(X[2], .04/(1.+10.*.5*.2/model.length_min)**2)

    def test_split_source_converges_to_coupled_ode(self):
        # Resolve production and decay independently with the acoustic
        # limit active throughout. The growing length reduces the RT rate.
        model = Turbulence(length_growth=.8, decay=2.5)

        def rhs(t, y):
            X, L = y
            gain = (model.seed+model.growth*X)*(1.-X/model.max_mach**2)
            return (gain-model.decay*X**1.5)/L, model.length_growth*np.sqrt(X)

        initial, dt = (.012, .04), .08
        ref = solve_ivp(rhs, (0., dt), initial, rtol=1.e-12, atol=1.e-15).y[:, -1]
        errors = []
        for n in (8, 16):
            X, L = initial
            for _ in range(n):
                X, L = source(X, L, 1./GAMMA, 1., True, 100., dt/n, model)
            errors.append(np.linalg.norm(np.array([X, L])/ref-1.))
        self.assertLess(errors[1], .27*errors[0])
        self.assertLess(errors[1], .001)

    def test_length_exchange_conserves_mass_weighted_inventory(self):
        x = np.geomspace(1., 4., 25)
        r = centers(x)
        one = np.ones_like(r)
        mass = volumes(x)
        L = np.where(r < 2., .2, .04)
        # Uniform temperature and variance give an exactly known, uniform
        # length source. The rest of the change is redistribution.
        model = Turbulence(length_growth=1., decay=0.)
        _, _, H, final = jax.jit(mix, static_argnums=8)(
            one/GAMMA, one, 0.*one, .04*one, mass, x, r, .1, model, L=L)
        expected = L+.02
        np.testing.assert_array_equal(H, 0.)
        self.assertLess(final[11], expected[11])
        self.assertGreater(final[12], expected[12])
        np.testing.assert_allclose(mass @ final, mass @ expected, rtol=1.e-14)

    def test_wind_exchanges_only_inside_shocks(self):
        x = np.geomspace(1., 4., 81)
        r = centers(x)
        i = np.arange(80)
        wind = (i < 40).astype(float)
        # Two Mach 3 shocks, with upstream gradients in every transported field.
        rho = np.repeat([.25, .75, 3., 1.], 20)
        p = np.repeat([.6, 6.6, 6.6, .6], 20)
        v = np.repeat([5., 1., 1., -1.], 20)
        T = p/rho*(1.+.003*np.maximum(abs(i-39.5)-24., 0.))
        mass, X, L = rho*volumes(x), .02+.0005*i, .01*r
        # No variance source, so only transport can change X. Trigger
        # saturated fluxes without relying on an upstream gradient being zero.
        model = Turbulence(length_growth=1., growth=0., seed=0., decay=0., mixing=1.e8)
        d = jax.jit(diagnostics, static_argnums=6)(T, rho, v, X, x, r, model, wind=wind, L=L)
        np.testing.assert_allclose(d["turbulent_diffusivity"], model.mixing*np.sqrt(GAMMA*T*X)*L)
        step = jax.jit(mix, static_argnums=8)
        final, variance, H, ell = step(T, rho, v, X, mass, x, r, .03, model, wind=wind, L=L)
        upstream = (i < 20) | (i >= 60)
        outside = np.r_[0:21, 60:81]
        np.testing.assert_array_equal(d["turbulent_power"][outside], 0.)
        np.testing.assert_array_equal(H[outside], 0.)
        for y, updated in ((T, final), (X, variance), (L, ell)):
            np.testing.assert_array_equal(updated[upstream], y[upstream])
        self.assertGreater(H[40], 0.)
        self.assertGreater(ell[40], L[40])
        np.testing.assert_allclose(mass*(final-T)/(GAMMA-1), -np.diff(H), atol=1.e-11)
        np.testing.assert_allclose(mass @ variance, mass @ X, rtol=1.e-14)
        tf, xf, hf, lf = step(T, rho, v, X, mass, x, r, .03, model, wind=np.zeros_like(wind), L=L)
        for before, after in ((T, tf), (X, xf), (0., hf), (L, lf)):
            np.testing.assert_array_equal(before, after)
