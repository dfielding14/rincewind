"""Monodisperse solutions of the homogeneous split and merger equations."""

from math import factorial
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from rincewind.clouds import Clouds, Sizes
from rincewind.multiphase import CP, exchange_cells
from rincewind.physics import GAMMA


def monodisperse(grid, split, merger):
    """One cell with constant rates a = split and K N₀/(2V) = merger."""
    V, N0, m0 = 4., .5, .125

    def kernel(s, model, cooling):
        return split, 2*V*merger/N0

    kernel.sectional = True
    weights = (grid == 1.).astype(float)
    # Keep the destruction mass fixed and well below the smallest grid center.
    model = Clouds(0., 0., Sizes(m0*grid, weights), .125, population=kernel,
                   f_mix=0., f_cool=0., c_drag=0., destroy_fraction=2.**-30/grid[0])
    gas = V*jnp.array([[1., 0., 2./(GAMMA-1), 0.]])
    cold = N0*jnp.asarray(weights[:, None, None])*jnp.array([m0, 0., m0*CP*model.temperature, 0., 1.])

    @jax.jit
    def evolve(steps, end=1.):
        def step(i, state):
            u, c, events = state
            u, c, ledger, _ = exchange_cells(u, c, jnp.array([V]), jnp.zeros(1), end/steps, model)
            return u, c, events+jnp.array([ledger.fragment[0], ledger.coagulate[0]])

        _, c, events = jax.lax.fori_loop(0, steps, step, (gas, cold, jnp.zeros(2)))
        count = c[:, 0, 4]/N0
        mass = c[:, 0, 0]/(N0*m0)
        return mass/jnp.where(count > 0., count, 1.), count, events/N0

    return evolve


def moments(x, n):
    """Count, spherical area, mass and two higher moments in initial units."""
    return np.array([n @ x**p for p in (0, 2/3, 1, 2, 3)])


class KineticSolutions(unittest.TestCase):
    def check_spectrum(self, evolve, mass, exact):
        errors = []
        for steps in (24, 48, 96):
            x, n, events = map(np.asarray, evolve(steps))
            self.assertTrue(np.all((n >= 0.) & (x >= 0.)))
            self.assertAlmostEqual(n.sum(), 1.+events[0]-events[1], places=12)
            self.assertAlmostEqual(n @ x, 1., places=12)
            errors.append(np.abs(n*x-mass).sum())
        np.testing.assert_allclose(np.array(errors[:-1])/errors[1:], 4., atol=.2)
        self.assertLess(errors[-1], 2.e-5)
        np.testing.assert_allclose(moments(x, n), exact, rtol=1.e-5)

    def test_equal_halves(self):
        j = np.arange(23, -1, -1)
        mass = np.array([np.exp(-1.)/factorial(i) for i in j])
        exact = np.exp(np.exp2(1.-np.array([0, 2/3, 1, 2, 3]))-1.)
        self.check_spectrum(monodisperse(np.exp2(-j), 1., 0.), mass, exact)

    def test_constant_merger_kernel(self):
        j = np.arange(1, 25)
        mass = j*np.exp2(-j-1)
        mass[-1] = (j[-1]+1)*np.exp2(-j[-1])  # Includes all overflow.
        tail = np.arange(1, 65)
        area = tail**(2/3) @ np.exp2(-tail-1)
        self.check_spectrum(monodisperse(j, 0., 1.), mass, [.5, area, 1., 3., 13.])

    def test_merger_tail_keeps_mass_but_loses_variance(self):
        x, n, _ = map(np.asarray, monodisperse(np.arange(1, 4), 0., 1.)(128))
        # The last bin pools all j >= 3. Their conditional mean is 4 and variance is 2.
        np.testing.assert_allclose(x, [1., 2., 4.], rtol=1.e-4)
        np.testing.assert_allclose(n, [.25, .125, .125], rtol=1.e-4)
        self.assertAlmostEqual(n @ x**2, 3.-.125*2., delta=1.e-4)

    def test_broadening_at_fixed_count(self):
        # Area from the independent Laplace transform in docs/kinetic-validation.md.
        exact = [.89797787132, 4.-3.*np.exp(-.5), 32.-72.*np.exp(-.5)+41.*np.exp(-.75)]
        errors = []
        for bins in (1, 4):
            grid = np.exp2(np.arange(-8*bins, 4*bins+1)/bins)
            x, n, events = map(np.asarray, monodisperse(grid, 1., 1.)(64))
            np.testing.assert_allclose(events, [1., 1.], rtol=1.e-12)
            count, area, mass, p2, p3 = moments(x, n)
            np.testing.assert_allclose([count, mass], 1., rtol=1.e-12)
            errors.append(np.abs(np.array([area, p2, p3])/exact-1.))
        np.testing.assert_array_less(errors[1], .1*errors[0])
        np.testing.assert_array_less(errors[1], [5.e-4, 5.e-3, 2.e-2])
