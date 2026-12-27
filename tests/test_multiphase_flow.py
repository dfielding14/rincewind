"""Pressureless ALE transport and the cold kinetic and gravity budgets."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from rincewind.cold_flow import transport_step, velocity, wave_limit
from rincewind.physics import potential
from rincewind.radial import centers, volumes


STEP = jax.jit(transport_step)
FREE = (0., 4.)
HC = .2


def clouds(x, mass, speed, gravity=FREE, wind=.3, count=2.):
    m, v = jnp.asarray(mass, float), jnp.asarray(speed, float)
    phi = potential(centers(x), *gravity)
    return jnp.column_stack((m, m*v, m*(.5*v**2 + HC + phi), m*wind, m*count))


class ColdFlow(unittest.TestCase):
    def step(self, C, x, xn, dt, gravity=FREE, src=None, sink=True):
        if src is None:
            src = jnp.zeros_like(C)
        result = STEP(C, x, xn, dt, src, gravity, HC, sink)
        self.assertTrue(result.ok)
        balance = (result.C - C - dt*src).sum(0) + result.outward
        expected = [0., result.force, -(result.merged + result.gravity_error).sum(), 0., 0.]
        np.testing.assert_allclose(balance, expected, atol=3.e-13)
        self.assertTrue(jnp.all(result.merged >= 0.))
        mass, _, energy, wind, count = result.C.T
        self.assertTrue(jnp.all((wind >= 0.) & (wind <= mass) & (count >= 0.)))
        np.testing.assert_allclose(energy, mass*(.5*velocity(result.C)**2
                                               + HC + potential(centers(xn), *gravity)))
        if gravity == FREE:
            np.testing.assert_array_equal(result.gravity_error, 0.)
        return result

    def test_geometric_conservation(self):
        x = jnp.array([1., 1.5, 2.5, 3.])
        xn = jnp.array([1., 1.6, 2.4, 3.])
        C = clouds(x, volumes(x), 0.)
        result = self.step(C, x, xn, .1)
        np.testing.assert_allclose(result.C, clouds(xn, volumes(xn), 0.), rtol=1.e-14)
        np.testing.assert_array_equal(result.merged, 0.)

    def test_crossing_and_separating_streams(self):
        x = jnp.arange(1., 5.)
        C = clouds(x, volumes(x)*jnp.array([1., 1., 0.]), [1., -1., 0.])
        colliding = self.step(C, x, x, .1)
        self.assertTrue(jnp.all(colliding.merged[:2] > 0.))
        self.assertTrue(jnp.all(abs(velocity(colliding.C)[:2]) < 1.))
        separating = self.step(C.at[:, 1].multiply(-1.), x, x, .1)
        np.testing.assert_allclose(velocity(separating.C), [-1., 1., 1.])
        np.testing.assert_allclose(separating.merged, 0., atol=1.e-25)

    def test_moving_source_and_gravity(self):
        x = jnp.arange(1., 5.)
        xn = x + jnp.array([0., -.03, .05, 0.])
        gravity = (1., 3.)
        C = clouds(x, [2., 0., 1.], [-.7, 0., .5], gravity)
        src = clouds(.5*(x+xn), [1., 3., 0.], .4, gravity, wind=1., count=7.)
        result = self.step(C, x, xn, .1, gravity, src)
        self.assertLess(result.force, 0.)
        self.assertGreater(result.merged[0], 0.)
        self.assertGreater(abs(result.gravity_error).max(), 0.)

    def test_falling_cloud_on_comoving_faces(self):
        x = jnp.arange(1., 5.)
        gravity = (1., 2.)  # Outside the truncation radius, g = -2/r².
        C = clouds(x, [0., 1., 0.], -.5, gravity)
        dt = .1
        vmid = -.5 - dt/centers(x)[1]**2
        xn = x.at[1:3].add(dt*vmid)
        result = self.step(C, x, xn, dt, gravity)
        np.testing.assert_allclose(result.C[:, 0], C[:, 0], atol=1.e-15)
        np.testing.assert_allclose(velocity(result.C)[1], vmid - dt/centers(xn)[1]**2)
        np.testing.assert_allclose(result.merged, 0., atol=1.e-25)

    def test_inner_wall_or_sink(self):
        x = jnp.arange(1., 5.)
        C = clouds(x, [1., 0., 0.], -1.)
        wall = self.step(C, x, x, .1, sink=False)
        self.assertGreater(wall.force, 0.)
        np.testing.assert_array_equal(wall.outward, 0.)
        sink = self.step(C, x, x, .1)
        self.assertGreater(sink.outward[0], 0.)
        self.assertEqual(sink.force, 0.)
        np.testing.assert_allclose(sink.outward, sink.outward[0]*C[0])

    def test_limits_and_predictor_vacuum(self):
        x = jnp.array([1., 2., 2.01, 3.])
        w = jnp.zeros_like(x)
        C = clouds(x, [1., 0., 0.], 0.)
        self.assertTrue(jnp.isinf(wave_limit(C, x, w, FREE, .35, 0.)))
        self.assertTrue(jnp.isfinite(wave_limit(C, x, w, (1., 3.), .35, 0.)))
        self.assertTrue(jnp.isfinite(wave_limit(0.*C, x, w, FREE, .35, 1.)))
        self.assertTrue(jnp.isfinite(wave_limit(C, x, w.at[1].set(.2), FREE, .35, 0.)))
        # Only the second stage sees an occupied, very narrow second shell.
        C = clouds(x, [1., 0., 0.], 1.)
        self.assertFalse(STEP(C, x, x, .1, 0.*C, FREE, HC, True).ok)
        self.step(C, x, x, .001)
