"""Energy exchange in concentric clouds with different Doppler widths."""

import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose

from rincewind.radhydro import cii, layers, shell_lines, shell_transfer
from rincewind.radiation.atoms import K_B, M_H

solve = jax.jit(shell_lines.solve)


def carbon(T, down):
    A = np.array([cii.A, 1., 0.])   # level 2 is unused
    energy = np.array([cii.ENERGY, 0., 0.])
    g = np.array([2., 0., 0.])
    rates = np.outer(down, [1., 0., 0.])
    up = rates*g*np.exp(-energy/(K_B*T[:, None]))
    return A, energy, g, up, rates


class ShellLines(unittest.TestCase):
    def test_uniform_sphere(self):
        T, down, N = np.array([120.]), 3.e-6, np.array([2.e18])
        width = np.sqrt(1.e10 + K_B*T/(12.*M_H))
        q = solve(layers.geometry([1.]), *carbon(T, down), N, width, np.zeros((1, 3)))
        sphere = cii.emission(T, down, column=N, sigma=1.e5)
        assert_allclose(q.levels[:, 1], sphere.upper, rtol=.001)
        assert_allclose(q.escaped[:, 0], N*sphere.power, rtol=.001)
        assert_allclose(q.destroyed, 0.)

    def test_cold_core_and_dusty_surface(self):
        grid = layers.geometry([.5, .4, .1])
        T = np.array([15., 600., 80.])
        atom = carbon(T, [1.e-5, 6.e-6, 0.])
        A, E, _, up, down = atom
        N = np.array([6.e18, 4.e18, 0.])  # no C⁺ in the dusty outer shell
        width = 1.e5*np.array([1., 3., 2.])
        dust = np.zeros((3, 3))
        thin = solve(grid, *atom, N*1.e-12, width, dust)
        p = up[:, 0]/(A[0]+up[:, 0]+down[:, 0])
        assert_allclose(thin.escaped[:, 0], A[0]*E[0]*p*N*grid.fraction*1.e-12, rtol=1.e-8)

        dust[2, 0] = 4.
        q = solve(grid, *atom, N, width, dust)
        self.assertLess(q.cooling[0, 0], 0.)   # inward line photons heat the core
        self.assertGreater(q.escaped[0, 0], 0.)
        self.assertGreater(q.destroyed[2, 0], 0.)
        assert_allclose(q.destroyed[:2], 0.)
        assert_allclose(q.escaped[2], 0.)
        net = q.levels[:, 0]*up[:, 0]-q.levels[:, 1]*down[:, 0]
        assert_allclose(q.cooling[:, 0], net*E[0]*N*grid.fraction, rtol=1.e-8)
        assert_allclose(q.cooling.sum(0), (q.escaped+q.destroyed).sum(0), rtol=1.e-10)
        # Independent equilibrium via layers.transfer with 32 rays per
        # annulus and 96 frequencies gives these gas and grain heat fractions.
        heat = np.array([-q.cooling[0, 0], q.destroyed[2, 0]])
        assert_allclose(heat/q.cooling.sum(), [.16885, .11528], atol=.002)

        def core_loss(scale):
            return solve(grid, *atom, N, scale*width, dust).cooling[0, 0]

        h = 1.e-5
        slope = (core_loss(1.+h)-core_loss(1.-h))/(2*h)
        assert_allclose(jax.grad(core_loss)(1.), slope, rtol=1.e-6)

    def test_three_levels_and_reciprocity(self):
        grid = layers.geometry([.73, .25, .02])
        width = 1.e5*np.array([1., 2., 7.])
        T = np.array([55., 600., 3200.])
        N = np.array([2.e20, 5.e18, 1.e18])
        A = np.array([1.e-4, 1.e-10, 2.e-5])
        E = K_B*np.array([225., 325., 100.])
        g = np.array([.6, .2, 1./3.])
        down = np.outer([20., 1., .2], [1.e-6, 3.e-7, 2.e-6])
        up = down*g*np.exp(-E/(K_B*T[:, None]))
        dust = np.outer([.4, .1, .02], (E/E[0])**2)
        q = solve(grid, A, E, g, up, down, N, width, dust)
        p = np.asarray(q.levels)
        self.assertTrue(np.all(p >= 0.))
        assert_allclose(p.sum(1), 1.)
        flow = up*p[:, (0, 0, 1)] - down*p[:, (1, 2, 2)]
        assert_allclose(q.cooling.sum(1), (flow @ E)*N*grid.fraction, rtol=1.e-8)
        assert_allclose(q.cooling.sum(0), (q.escaped+q.destroyed).sum(0), rtol=1.e-9)

        _, _, pair = jax.jit(shell_transfer.transfer)(grid, q.depth, dust, width)
        reciprocal = pair*grid.fraction[:, None, None]/width[None, :, None]
        assert_allclose(reciprocal, reciprocal.swapaxes(0, 1), rtol=1.e-12)

    def test_weak_amplification_in_an_oxygen_skin(self):
        # The warm 1% by volume inverts the 145 micron line. Even the
        # longest chord through that skin spans only 8.2% of a diameter.
        grid = layers.geometry([.99, .01])
        T = np.array([50., 2300.])
        A = np.array([8.91e-5, 1.34e-10, 1.75e-5])
        E = K_B*np.array([227.7, 326.6, 98.9])
        g = np.array([.6, .2, 1./3.])
        down = 1.e-6*np.array([[3., 2.8, 2.5], [9.7, 8.1, 11.4]])
        up = down*g*np.exp(-E/(K_B*T[:, None]))

        N = np.full(2, 1.3e19)
        width = 1.e5*np.array([2., 2.2])
        q = solve(grid, A, E, g, up, down, N, width, np.zeros_like(up))
        self.assertLess(q.depth[1, 2], -.83)
        self.assertGreater(q.depth[1, 2]*np.sqrt(1.-.99**(2/3)), -.15)
        self.assertTrue(np.isfinite(q.cooling).all())
        assert_allclose(q.cooling.sum(0), q.escaped.sum(0), rtol=1.e-10)

    def test_reject_strong_inversion(self):
        # Collisions pump level 2. Level 1 decays rapidly to ground.
        A = np.array([1.e-3, 1.e-10, 1.e-6])
        E = K_B*np.array([100., 101., 1.])
        down = np.tile([0., 1.e-6, 0.], (3, 1))
        up = down*np.exp(-E/(300.*K_B))
        q = solve(layers.geometry([.7, .2, .1]), A, E, np.ones(3), up, down,
                  np.array([5.e14, 1.e10, 1.e10]), np.full(3, 1.e5), np.zeros((3, 3)))
        self.assertLess(q.depth[0, 2], -1.)
        self.assertTrue(np.isnan(q.cooling).all())
