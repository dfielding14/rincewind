"""One shared exchange operator for energy, eddy size and charge fractions."""

import unittest

import jax
import numpy as np

from rincewind.bounded import exchange


solve = jax.jit(exchange)


class BoundedExchange(unittest.TestCase):
    def test_resolved_mode_keeps_its_diffusivity_on_finer_meshes(self):
        # A cap on exchanged mass alone would give D <= speed * dx.
        # This small amplitude mode is below the scalar flux limit.
        D, speed, dt = .2, .1, .01
        for n in (16, 64):
            dx = 1./n
            mode = .01*np.cos(np.pi*dx*(np.arange(n)+.5))
            y = (1.+mode)[:, None]
            after, _ = solve(y, np.full(n, dx), np.full(n-1, D/dx),
                             np.full((n-1, 1), speed), dt)
            rate = D*(2*np.sin(np.pi*dx/2)/dx)**2
            np.testing.assert_allclose(after[:, 0], 1.+mode/(1.+dt*rate), rtol=2.e-15)

    def test_small_mesh_matches_backward_euler_when_uncapped(self):
        for n in (2, 3):
            mass = np.arange(1., n+1)
            y = np.column_stack((mass**2, np.zeros(n)))
            link = mass[:-1]
            cap = np.tile([100., 0.], (n-1, 1))
            dt = .25
            after, H = solve(y, mass, link, cap, dt)
            gradient = np.diff(np.eye(n), axis=0)
            matrix = np.diag(mass) + dt*gradient.T @ np.diag(link) @ gradient
            expected = np.linalg.solve(matrix, mass[:, None]*y)
            np.testing.assert_allclose(after, expected, rtol=2.e-15)
            np.testing.assert_allclose(H[1:-1], -dt*link[:, None]*np.diff(expected, axis=0))
            np.testing.assert_array_equal(np.asarray(H)[[0, -1]], 0.)
            np.testing.assert_array_equal(after[:, 1], 0.)

    def test_insulated_interface_and_zero_step(self):
        y = np.array([[1., 4.], [1., 4.], [3., 1.], [2., 2.]])
        mass = np.ones(4)
        link = np.array([10., 0., 10.])
        cap = np.ones((3, 2))
        after, H = solve(y, mass, link, cap, 0.)
        np.testing.assert_array_equal(after, y)
        np.testing.assert_array_equal(H, 0.)
        after, H = solve(y, mass, link, cap, 1.)
        np.testing.assert_array_equal(after[:2], y[:2])
        np.testing.assert_array_equal(H[:3], 0.)
        self.assertGreater(H[3, 0], 0.)

    def test_weak_link_on_flat_profile_preserves_coupled_bounds(self):
        # Heat can flow across the initially flat middle face during an
        # implicit step. Clipping just its heat afterwards can create extrema.
        mass = np.array([1., .03, 2., 4.])
        ion = np.array([1., 0., 0., 0.])
        k = np.array([.1, 0., .0001, .001])
        length = np.array([3., 0., 1., 2.])
        y = np.column_stack((1.+ion, k, k*length, ion, 1.-ion))
        dt = 3.
        cap = np.ones((3, 5))
        cap[1, 0] = 1.e-5
        after, H = map(np.asarray, solve(y, mass, np.full(3, 1.e8), cap, dt))
        self.assertGreater(H[2, 0], 0.)
        self.assertTrue(np.all(abs(H[1:-1]) <= dt*cap*(1+1.e-14)))
        np.testing.assert_allclose(mass[:, None]*(after-y), -np.diff(H, axis=0), atol=1.e-15)
        np.testing.assert_allclose(mass @ after, mass @ y, rtol=2.e-15)
        self.assertTrue(np.all(after >= y.min(axis=0)))
        self.assertTrue(np.all(after <= y.max(axis=0)))
        new_length = after[:, 2]/after[:, 1]
        self.assertGreaterEqual(new_length.min(), 1.)
        self.assertLessEqual(new_length.max(), 3.)
        np.testing.assert_allclose(after[:, 3]+after[:, 4], 1., rtol=2.e-15)
        # Isothermal hydrogen has e proportional to 1 + ionized fraction.
        np.testing.assert_allclose(after[:, 0], 1.+after[:, 3], rtol=2.e-15)
