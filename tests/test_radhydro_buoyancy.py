"""Pressure work, buoyancy and an adiabatic cloud in a traveling atmosphere."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind.radhydro import buoyancy, gas


def hot(g, P, rho=1., velocity=0.):
    m = rho*g.volume
    E = 1.5*g.volume*P+m*(g.phi+.5*velocity**2)
    return jnp.stack((m, m*velocity, E, 0.*m), axis=-1)


def clouds(g, m, h, velocity=0.):
    E = m*(h+g.phi+.5*velocity**2)
    return jnp.stack((m, m*velocity, E, 0.*m, m, .2*m), axis=-1)


class CloudPressure(unittest.TestCase):
    def test_adiabatic_compression_with_backreaction(self):
        g = gas.grid(np.array([0., 1., 3., 7.])*1.e18, 1.e18,
                     lambda r: 3.e-5*r-2.e14)
        P = np.array([2., 3., 1.])*1.e-12
        h = np.array([[2.e12], [5.e12]])
        H = P*g.volume*np.array([[.1, .12, .01], [.09, 0., .06]])
        C = clouds(g, H/h, h, 1.e7)
        # Choose the heat input for known final pressure ratios.
        x = np.array([2., .25, 1.])
        work = H*(x**.4-1.)
        U = hot(g, P*x+work.sum(0)/(1.5*g.volume), 1.e-27, 1.e8)
        A, B, transfer = jax.jit(buoyancy.compress)(g, U, C, P)
        assert_allclose(buoyancy.pressure(g, A)/P, x, rtol=1.e-13)
        assert_allclose(transfer/(P*g.volume), work/(P*g.volume), atol=2.e-14)
        assert_allclose(A[:, 2]+B[..., 2].sum(0), U[:, 2]+C[..., 2].sum(0), rtol=2.e-15)
        assert_array_equal(B[..., :2], C[..., :2])
        assert_array_equal(B[..., 3:], C[..., 3:])

        K = .3*1.5*g.volume*buoyancy.pressure(g, U)
        KL = jnp.stack((K, K*1.e16), axis=-1)
        K1, moment = buoyancy.eddies(g, U, A, KL).T
        assert_allclose(K1/(1.5*g.volume*P*x), .3, rtol=1.e-13)
        assert_allclose(moment/K1*np.sqrt(K1/K), 1.e16, rtol=1.e-14)

    def test_hydrostatic_buoyancy(self):
        # An isothermal atmosphere with P/rho = 1 and gravity -1.
        g = gas.grid([0., 1., 2., 4.], 1., lambda r: r)
        P = np.exp(-g.center)
        U = hot(g, P, P)
        chi = np.array([[2.], [50.]])
        m = .01*chi*P*g.volume
        C = clouds(g, m, 2.5/chi)
        dt = 1.e-6*buoyancy.limit(g, U, C)
        A, B, impulse = jax.jit(buoyancy.kick)(g, U, C, dt)
        # Buoyancy offsets gravity by 1/chi at rest.
        assert_allclose(chi*impulse/(m*dt), 1., rtol=2.e-12)
        assert_allclose(A[:, 1], -B[..., 1].sum(0), rtol=1.e-15)
        assert_array_equal(A[:, 2:], U[:, 2:])
        assert_array_equal(B[..., 2:], C[..., 2:])
        self.assertTrue(np.isinf(buoyancy.limit(g, U, C*0.)))

    def test_parcel_in_traveling_pressure_profile(self):
        # Follow a trace cloud in P = exp[slope (r - wave*t)] to t=1.
        # In the wave frame h + (u-wave)^2/2 and h P^(-2/5) are constant.
        g = gas.grid([0., 1., 2., 4.], 1.)
        wave, slope, u0, h0 = 2., -.9, 1., 2.
        b = np.sqrt(2*h0+(u0-wave)**2)
        y0 = np.arctanh((u0-wave)/b)
        y1 = y0-.2*slope*b
        h1 = h0*(np.cosh(y0)/np.cosh(y1))**2
        travel = wave+np.log(h1/h0)/(.4*slope)
        target = np.array([travel, wave+b*np.tanh(y1), h1])
        m = jnp.array([[0., 1.e-10, 0.]])
        C = clouds(g, m, h0, u0)

        @jax.jit
        def solve(steps):
            dt = 1./steps

            def step(i, state):
                old, U, c = state
                _, c, _ = buoyancy.kick(old, U, c, .5*dt)
                dx = dt*c[0, 1, 1]/m[0, 1]
                new = old._replace(center=old.center+dx)
                P0 = buoyancy.pressure(old, U, at=new.center)
                pulse = jnp.exp(slope*(new.center-wave*(i+1)*dt))
                trial, c, _ = buoyancy.kick(new, hot(new, pulse), c, .5*dt)
                after, c, _ = buoyancy.compress(new, trial, c, P0)
                return new, after, c

            U = hot(g, jnp.exp(slope*g.center))
            end, _, c = jax.lax.fori_loop(0, steps, step, (g, U, C))
            v, E = c[0, 1, 1:3]/m[0, 1]
            return jnp.array([end.center[1]-g.center[1], v, E-.5*v*v])

        coarse, fine = solve(16), solve(64)
        assert_allclose(fine, target, rtol=.004)
        self.assertLess(np.linalg.norm(fine-target), .3*np.linalg.norm(coarse-target))
