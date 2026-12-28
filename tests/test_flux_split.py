"""Check moving face work, advected energy and the integral of conducted heat."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from rincewind.inflow import Reservoir
from rincewind.physics import GAMMA, Transport, conduct, potential
from rincewind.radial import centers, face_fluxes, rate, volumes
from rincewind.riemann import hllc


class FluxSplit(unittest.TestCase):
    def test_uniform_flow_through_moving_faces(self):
        x = jnp.linspace(1., 2., 6)
        area = 4*jnp.pi*x**2
        rho, v, p = 2., 2.4, .6
        q = jnp.tile(jnp.array([rho, v, p, .3]), (5, 1))
        # The probes sample a comoving face, both supersonic branches and
        # a subsonic flow with negative mass flux. The lab flow is supersonic.
        w = jnp.array([0., v, v+.2, -.5, 4., 0.])
        i = jnp.array([1, 4, 3, 2, 1])
        gravity = (1., 2.)
        args = q, x, area, w, gravity, None
        rhs, F, force, extra = rate(*args, probes=i)
        for observed, default in zip((rhs, F, force), rate(*args)):
            np.testing.assert_array_equal(observed, default)
        mass = area[i]*rho*(v-w[i])
        work, kinetic, binding, hlle = extra.T
        np.testing.assert_allclose(F[i, 0], mass, atol=1.e-13)
        np.testing.assert_allclose(work, area[i]*w[i]*p)
        np.testing.assert_allclose(kinetic, .5*v*v*mass, atol=1.e-13)
        np.testing.assert_allclose(binding, potential(x[i], *gravity)*mass, atol=1.e-13)
        np.testing.assert_array_equal(hlle, 0.)
        np.testing.assert_allclose(F[i, 2]-work-kinetic-binding,
                                   GAMMA/(GAMMA-1)*p/rho*mass, atol=1.e-13)

    def test_colliding_flows_and_hlle_rarefaction(self):
        # Mirror the velocities about a moving face. Net mass flux vanishes.
        speed = jnp.ones(2)
        left = jnp.array([[1., 3., .1], [1., -1., .1]])
        right = left[::-1]
        F, (p, v, hlle) = hllc(left, right, speed, GAMMA, probes=jnp.arange(2))
        np.testing.assert_array_equal(F, hllc(left, right, speed, GAMMA))
        np.testing.assert_allclose(F[:, 0], 0., atol=1.e-14)
        np.testing.assert_array_equal(hlle, [False, True])
        np.testing.assert_allclose(v, speed)
        np.testing.assert_allclose(p[0]*speed[0], F[0, 2])
        self.assertGreater(p[1], 0.)  # Estimated from the conservative HLL state.

    def test_reservoir_override(self):
        outer = jnp.array([2., -.8, .1])
        reservoir = Reservoir(jnp.array([1., 0., 100.]), outer, None, None)
        q = jnp.array([[1., -.1, .4, 0.], [1., -.5, .4, 0.]])
        F, extra = face_fluxes(q, q, jnp.ones(3), jnp.zeros(3), jnp.zeros(3),
                               reservoir, probes=jnp.array([0, 2]))
        speed = -.8*(.1/.4)**(1/GAMMA)
        np.testing.assert_allclose(F[0, 0], 0.)  # Closed sink.
        np.testing.assert_allclose(F[-1, 0], -1.6)
        np.testing.assert_allclose(extra, [[0., 0., 0., 0.], [0., -.8*speed**2, 0., 0.]])

    def test_inner_reflection_does_not_switch_pressure_at_zero_mass_flux(self):
        inward = jnp.array([1., -.5, .4])
        reservoir = Reservoir(inward, inward, None, None)
        area = jnp.ones(3)

        def solve(v, p, index):
            q = jnp.tile(jnp.array([1., v, p, 0., 1., index]), (2, 1))
            F, extra = face_fluxes(q, q, area, 0.*area, 0.*area, reservoir, probes=jnp.array([0]))
            return F[0], extra[0]

        p = 1.+jnp.linspace(-1.e-13, 1.e-13, 32)
        mirror = jax.jit(jax.vmap(solve, in_axes=(None, 0, None)))
        for v, index in ((.06, GAMMA), (.06, 2.5), (5., GAMMA)):
            F, extra = mirror(v, p, index)
            base = np.maximum(1.-.5*(index-1.)*v/np.sqrt(index*p), 0.)
            expected = p*base**(2.*index/(index-1.))
            np.testing.assert_allclose(F[:, 1], expected, rtol=2.e-14)
            np.testing.assert_array_equal(np.asarray(F)[:, [0, 2, 3]], 0.)
            np.testing.assert_array_equal(extra, 0.)

    def test_conduction_integral_per_cell(self):
        x = jnp.linspace(1., 2., 5)
        T = jnp.array([.1, 1., 1.01, 5.])
        m = volumes(x)
        # In the saturated case the average Spitzer flux at face 2 exceeds
        # its cap before the final correction. Include the unsaturated channel.
        solve = jax.jit(conduct, static_argnames=("transport",))
        for k in (Transport(diffusivity=.01),
                  Transport(diffusivity=.001, spitzer=100., saturation=.01)):
            args = T, jnp.ones(4), jnp.zeros(4), m, x, centers(x), .06, k
            final, heat = solve(*args, probes=jnp.arange(5))
            np.testing.assert_allclose(final, solve(*args), rtol=1.e-14)
            np.testing.assert_array_equal(np.asarray(heat)[[0, -1]], 0.)
            self.assertLess(heat[2], 0.)  # The outer cells heat the inner ones.
            np.testing.assert_allclose(m*(final-T)/(GAMMA-1), -jnp.diff(heat), atol=1.e-12)
