"""An evolving interface changes gross mass transfer while ram drag sees a sphere."""

from dataclasses import replace
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from rincewind.cloud_laws import MixingParcel
from rincewind.clouds import Clouds, Sizes, local, rates, sphere_measure
from rincewind.multiphase import CP, exchange_cells
from rincewind.physics import GAMMA


class CloudArea(unittest.TestCase):
    # R = 1, chi = 100, cold sound speed 1, effective number 1.
    model = Clouds(0., 0., 1., 1./GAMMA, law=MixingParcel(stretch=1.), f_mix=1., f_cool=1.)
    rho = 3./(400.*np.pi)
    volume = jnp.array([1.e13/rho])
    gas = jnp.array([[1., 10., 50.+100./(GAMMA*(GAMMA-1)), 1.]])*1.e13
    cold = jnp.array([[1., 0., CP/GAMMA, 0., 1.]])

    def test_rate_response_to_shape_and_driving_length(self):
        q = jnp.array([[self.rho, .1, self.rho*100./GAMMA]])
        field = lambda s: dict(sigma=2., driving_length=64., inv_cool=10.)
        B = sphere_measure(self.cold)
        args = q, self.cold, self.model, None
        s = local(*args, surface=3.*B, fields=field)
        a = rates(*args, surface=B, fields=field)
        b = rates(*args, surface=3.*B, fields=field)
        np.testing.assert_allclose(b[:2], 3.*np.asarray(a[:2]))
        np.testing.assert_array_equal(b[2:], a[2:])
        # The relative rms speed on scale R=1 is 2/4. It limits stretching.
        drive = self.model.law.stretch_rate(s, b.grow, b.loss)
        np.testing.assert_allclose(drive, np.hypot(.1, .5)*b.grow/(b.grow+b.loss))
        with self.assertRaisesRegex(ValueError, 'surface'):
            exchange_cells(self.gas, self.cold, self.volume, 0., .01, self.model)

    def test_growth_dilution_and_stripping(self):
        # Pressure is constant to 1e-13. In pure growth with capped speed 1,
        # d[m^(1/3) x]/dt = 1. With pure stripping, x/M stays constant.
        for growth in (False, True):
            model = replace(self.model, f_mix=float(not growth), f_cool=float(growth), c_drag=0.)
            start = sphere_measure(self.cold)*(1. if growth else 3.)

            @jax.jit
            def solve(n):
                def step(i, state):
                    U, C, B = state
                    U, C, info, _ = exchange_cells(U, C, self.volume, 0., 1./n, model, surface=B,
                                                   fields=lambda s: dict(inv_cool=1.))
                    return U, C, info.surface
                _, C, B = jax.lax.fori_loop(0, n, step, (self.gas, self.cold, start))
                x = B/sphere_measure(C)-1.
                return (x*jnp.cbrt(C[:, 0])-1. if growth else x/C[:, 0]-2.)[0]

            errors = np.abs([solve(n) for n in (20, 40, 80)])
            np.testing.assert_allclose(errors[:-1]/errors[1:], 4., atol=.2)
            self.assertLess(errors[-1], 1.e-5)

    def test_splits_consume_existing_excess_area(self):
        def split(s, m, table):
            return (s.mass > .75).astype(float), 0.

        split.sectional = True
        model = replace(self.model, mass=Sizes([.5, 1.], [0., 1.]), population=split,
                        f_mix=0., f_cool=0., c_drag=0.)
        cold = jnp.stack((0.*self.cold, self.cold))
        B = sphere_measure(cold)
        for shape in (1., 2.):
            _, c, b, _ = exchange_cells(self.gas, cold, self.volume, 0., .05, model,
                                        temperature=model.temperature, surface=shape*B)
            self.assertGreater(b.fragment[0], 0.)
            if shape == 2.:
                np.testing.assert_allclose(b.surface.sum(), shape*B.sum())
                np.testing.assert_allclose(b.surface[0]/sphere_measure(c)[0], shape*2.**(-1./3.))
            else:
                np.testing.assert_allclose(b.surface, sphere_measure(c))
                self.assertGreater(b.surface.sum(), B.sum())

    def test_balanced_exchange_saturates(self):
        # Comoving turbulence with cooling chosen so G=L, hence R=1.
        # The Riccati equation is dx/dt = 1 - a*x*(1+x).
        gas = self.gas.at[:, 1].set(0.).at[:, 2].add(-50.*self.gas[:, 0])
        model = self.model
        field = lambda s: dict(inv_cool=2./3., sigma=2.)
        rate = .01 * 2.**.25 * 10./11.
        a = 4.*rate/3.
        root = (np.sqrt(1.+4./a)-1.)*.5
        decay = np.exp(-a*(1.+2.*root)*20.)
        exact = root*(1.-decay)/(1.+decay*root/(root+1.))

        def step(i, state):
            C, area = state
            _, C, b, _ = exchange_cells(gas, C, self.volume, 0., .02, model,
                                        fields=field, surface=area)
            return C, b.surface
        C, area = jax.lax.fori_loop(0, 1000, step, (self.cold, sphere_measure(self.cold)))
        np.testing.assert_allclose(C[:, 0], 1., rtol=1.e-10)
        np.testing.assert_allclose(area-1., exact, rtol=1.e-5)
