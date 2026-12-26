"""Radiative entrainment bounds and conservative, shock-guarded exchange."""
import unittest

import jax
import numpy as np

from rincewind.entrainment import heat_links
from rincewind.physics import Cooling, GAMMA
from rincewind.radial import centers, volumes
from rincewind.turbulence import Turbulence, diagnostics, mix


class Entrainment(unittest.TestCase):
    def test_scalings_and_acoustic_ceiling(self):
        T = np.tile([4., 1.], 4)
        # Lower pressure 2, T_mix = 2 and Lambda(2) = 5 give t_cool,p = 1.
        rho = np.where(T == 4., 3., 2.)/T
        curve = Cooling([1., 4., 10.], [2.5, 10., 5.])
        area = np.arange(1., 8.)
        u = np.full(7, .1)
        da = np.array([1/16, 1/4, 1., 16., 256., 1.e16, 0.])
        length = da*u
        u[-1], length[-1] = 0., 1.  # Blocked face with a finite eddy size.
        model = Turbulence(entrainment=.4)
        link, cap, inflow, measured = jax.jit(heat_links, static_argnums=7)(
            T, rho, u, length, area, 1.e6*u, model, curve)
        expected = np.array([.01, .02, .04, .08, .16, np.sqrt(4.*GAMMA), 0.])
        np.testing.assert_allclose(measured, da)
        np.testing.assert_allclose(inflow, expected)
        np.testing.assert_allclose(cap, area*2.*np.maximum(u, 2.5*expected))
        np.testing.assert_allclose(link*abs(np.diff(T)), cap)

    def test_unsaturated_enthalpy_flux_and_cooling_cutoff(self):
        T = np.array([1., 1., 4., 16., 4.])
        rho, u = 1./T, np.full(4, .1)
        base = np.array([1., 1.e-4, 1.e-4, 0.])
        # A mixed state exactly at the cutoff does not radiate.
        curve = Cooling.power_law(1.e4, 0., 2.)
        for cooling in (None, curve):
            link, cap, inflow, da = heat_links(
                T, rho, u, np.ones(4), np.ones(4), base, Turbulence(entrainment=1.), cooling)
            np.testing.assert_allclose(link, 2.5*base)
            np.testing.assert_array_equal(np.asarray(link*np.diff(T))[[0, -1]], 0.)
            off = slice(None) if cooling is None else slice(2)
            np.testing.assert_array_equal(da[off], 0.)
            np.testing.assert_array_equal(inflow[off], 0.)
            np.testing.assert_array_equal(cap[off], u[off])
            if cooling is not None:
                self.assertGreater(cap[2], u[2])

    def test_integrated_heat_between_shocks(self):
        x = np.geomspace(1., 4., 81)
        r = centers(x)
        i = np.arange(80)
        wind = (i < 40).astype(float)
        rho = np.repeat([.25, .75, 3., 1.], 20)
        p = np.repeat([.6, 6.6, 6.6, .6], 20)
        v = np.repeat([5., 1., 1., -1.], 20)
        T = p/rho*(1.+.003*np.maximum(abs(i-39.5)-24., 0.))
        X, mass = .02+.0005*i, rho*volumes(x)
        model = Turbulence(seed=0., growth=0., decay=0., mixing=1.e8, entrainment=.4)
        curve = Cooling.power_law(100., 0., .1)
        dt = .03

        @jax.jit
        def solve(T, rho, v, wind):
            d = diagnostics(T, rho, v, X, x, r, model, wind=wind, cooling=curve)
            final, scalar, H = mix(T, rho, v, X, mass, x, r, dt, model, wind=wind, cooling=curve)
            return d, H, mass*(final-T)/(GAMMA-1), scalar-X

        d, H, gain, change = solve(T, rho, v, wind)
        upstream = (i < 20) | (i >= 60)
        outside = np.r_[0:21, 60:81]
        for name in ("turbulent_power", "turbulent_heat_cap", "turbulent_entrainment_speed", "turbulent_damkohler"):
            np.testing.assert_array_equal(d[name][outside], 0.)
        np.testing.assert_array_equal(H[outside], 0.)
        np.testing.assert_array_equal(gain[upstream], 0.)
        np.testing.assert_array_equal(change[upstream], 0.)
        self.assertGreater(d["turbulent_damkohler"][40], 1.)
        self.assertGreater(H[40], 0.)
        self.assertLess(H[40], dt*d["turbulent_power"][40])
        self.assertTrue(np.all(abs(H) <= dt*d["turbulent_heat_cap"]*(1.+1.e-12)))
        np.testing.assert_allclose(gain, -np.diff(H), atol=1.e-12)
        np.testing.assert_allclose([gain[40:].sum(), -gain[:40].sum()], H[40], rtol=1.e-12)

        d, H, gain, change = solve(T, rho, v, np.zeros_like(wind))
        for value in (d["turbulent_heat_cap"], H, gain, change):
            np.testing.assert_array_equal(value, 0.)
