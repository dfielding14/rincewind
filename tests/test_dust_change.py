"""Radius evolution and the closed elemental inventory of a gas phase."""

import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import quad

from dust_inputs import plasma
from rincewind.dust.change import evolve, growth, sputtering
from rincewind.dust.model import grains, mixture, radius
from rincewind.radiation.atoms import K_B

advance = jax.jit(evolve)


class GrainEvolution(unittest.TestCase):
    def setUp(self):
        net = plasma()
        optics = (np.array([1.e-5]),) + (np.ones((1, 2, net.photon.size)),)*3
        self.m = mixture(net, sizes=[1.e-6, 1.e-5], optics=optics)
        self.gas = 1.e59*np.array([1., 2.7e-4, 4.9e-4, 4.e-5, 3.2e-5, 3.16e-5])

    def test_erosion_fits(self):
        m = self.m._replace(yield_index=np.arange(4))
        # Choban Table 3 in log10(micron yr^-1 cm^3), evaluated at integer log T.
        p = np.array([[-6.7294688, -6.4949088, -6.8845312],
                      [-6.1883616, -5.6949366, -5.8444384],
                      [-6.1412384, -5.5717984, -5.5215616]])
        speed = jax.jit(sputtering)(m, 7., np.array([1.e6, 1.e7, 1.e8]))
        assert_allclose(speed[:, 1:], 7.e-4*10.**p/31557600., rtol=2.e-11)
        assert_allclose(sputtering(m, 2., 2.e6)[0], 4.48e-18, rtol=1.e-14)
        assert_array_equal(sputtering(m, 2., 9999.), 0.)
        assert_array_equal(sputtering(m, 2., 1.e11), sputtering(m, 2., 1.e10))

    def test_radius_translation_and_vaporization(self):
        m = self.m
        initial = grains(m, np.full(4, 1.e31))
        speed = np.asarray(sputtering(m, .1, 1.e7))
        dt = 2.5e-6/speed.min()
        expected = np.maximum(m.size - speed*dt, 0.)
        self.assertEqual(np.count_nonzero(expected), 2)
        g, release = advance(m, initial, self.gas, dt, .1, 1.e7, cold=1.)
        assert_allclose(radius(m, g), expected, rtol=1.e-10)
        assert_array_equal(g.number, np.where(expected > 0., initial.number, 0.))
        assert_allclose(release, (initial.mass - g.mass) @ m.nuclei, rtol=1.e-14)
        half, first = advance(m, initial, self.gas, dt/2., .1, 1.e7)
        end, last = advance(m, half, self.gas + first, dt/2., .1, 1.e7)
        assert_allclose(end.mass, g.mass, rtol=1.e-12)
        assert_allclose(first + last, release, rtol=1.e-14)

    def test_collision_limited_silicate(self):
        m = self.m
        gas = np.stack((self.gas, self.gas))
        gas[:, -1] = 1.2*gas[:, 4]  # More Fe than Si, but Fe arrives more slowly.
        gas[1, 2] = 1.5*gas[1, 4]  # Four O nuclei are needed per Si.
        key = [5, 2]
        n = 500.*gas[[0, 1], key]/gas[:, 0]
        flux = n*np.sqrt(8.*K_B*50./(np.pi*m.atomic_mass[key]))
        v = flux/(4.*m.density[2]*m.nuclei[2, key])
        assert_allclose(growth(m, gas, 500., 50., 1.)[:, 2], v, rtol=1.e-14)

    def test_stiff_competition(self):
        # Metallic Fe shares its gas reservoir with both silicate sizes.
        m = self.m
        b, rho = np.array(m.nuclei), np.array(m.density)
        b[0] = 0.
        b[0, -1], rho[0] = 1./m.atomic_mass[-1], 7.9
        m = m._replace(nuclei=b, density=rho)
        initial = grains(m, np.full(4, 1.e31))
        gas = np.stack((self.gas, self.gas))
        gas[1, 3] = 0.  # Without Mg, only C and Fe grains can grow.
        g, delta = advance(m, initial, gas, 1.e30, 500., 60., 1.)
        self.assertTrue(np.all(gas + delta >= 0.))
        assert_allclose(-delta[:, [1, -1]], gas[:, [1, -1]], rtol=1.e-14)
        assert_allclose(gas + delta + g.mass @ b, gas + initial.mass @ b, rtol=1.e-14)
        assert_array_equal(g.number, np.broadcast_to(initial.number, g.mass.shape))
        da = np.asarray(radius(m, g)) - m.size
        self.assertTrue(np.all(da[0] > 0.))
        assert_allclose(da[0, 2], da[0, 3], rtol=1.e-13)
        assert_array_equal(g.mass[1, 2:], initial.mass[2:])
        assert_array_equal(g.mass[0, 1], g.mass[1, 1])
        self.assertGreater(da[1, 0], da[0, 0])

    def test_closed_box_growth_convergence(self):
        m, gas = self.m, self.gas
        mass = np.zeros(4)
        mass[0] = gas[1]*m.atomic_mass[1]  # Equal initial carbon in gas and grains.
        initial = grains(m, mass)
        n, T, cold = 100., 80., .7
        flux = cold*n*gas[1]/gas[0]*np.sqrt(8.*K_B*T*m.atomic_mass[1]/np.pi)
        v = flux/(4.*m.density[0])
        assert_allclose(growth(m, gas, n, T, cold)[0], v, rtol=1.e-14)
        # u = a/a0, tau = t v/a0 gives du/dtau = 2 - u^3.
        t = m.size[0]/v * quad(lambda u: 1./(2. - u**3), 1., 1.2)[0]

        @jax.jit
        def solve(steps):
            def step(_, pair):
                g, available = pair
                new, delta = evolve(m, g, available, t/steps, n, T, cold)
                return new, available + delta
            g, end = jax.lax.fori_loop(0, steps, step, (initial, gas))
            return radius(m, g)[0]/m.size[0], end + g.mass @ m.nuclei

        errors = []
        for steps in (8, 16, 32, 64):
            u, total = solve(steps)
            errors.append(abs(float(u) - 1.2))
            assert_allclose(total, gas + mass @ m.nuclei, rtol=2.e-14)
        assert_allclose(np.array(errors[:-1])/errors[1:], 4., rtol=.1)

    def test_empty_and_inactive_phases(self):
        m = self.m
        initial = grains(m, np.array([[1.e31]*4, [0.]*4])[:, None, :])
        gas = np.broadcast_to(self.gas, (5, 6)).copy()
        gas[0] = 0.
        g, delta = advance(m, initial, gas, 1.e14, np.array([100., 100., 0., 100., 100.]),
                           np.array([30., 301., 1.e7, 0., 30.]), np.array([1., 1., 1., 1., 0.]))
        assert_array_equal(g.mass, np.broadcast_to(initial.mass, (2, 5, 4)))
        assert_array_equal(g.number, np.broadcast_to(initial.number, (2, 5, 4)))
        assert_array_equal(delta, np.zeros((2, 5, 6)))
        g, delta = advance(m, initial, gas, np.array([[0.], [1.e25]]), 500., 30., 1.)
        assert_array_equal(g.mass, np.broadcast_to(initial.mass, (2, 5, 4)))
        assert_array_equal(delta, 0.)
