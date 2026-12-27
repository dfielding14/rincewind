"""Extensive dust inventories and radiation budgets shared between phases."""

import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from dust_inputs import plasma
from rincewind import dust
from rincewind.radhydro import gas, hydrogen, rays


class Dust(unittest.TestCase):
    def setUp(self):
        self.net = plasma()
        k = np.full((1, 2, len(self.net.photon)), 5.e4)
        self.optics = dust.Optics(np.array([1.e-5]), k, k, .1*k)
        self.model = dust.mixture(self.net, optics=self.optics, sizes=4)
        self.ions = 1.e36*(self.net.electrons == self.net.weight)  # singly charged

    def test_mrn_area_per_mass(self):
        net, m = self.net, self.model
        y, g = dust.seed(m, net, self.ions)
        a = dust.radius(m, g)
        assert_allclose(a, m.size, rtol=1.e-14)
        assert_allclose(np.asarray(dust.solid(m, net, g))[[1, 5]], 1.e36*np.array([.3, .9]))
        assert_array_equal(y[:2], self.ions[:2])
        assert_allclose(y @ net.members + dust.solid(m, net, g), 1.e36, rtol=5.e-15)
        area = np.sum(np.pi*a**2*g.number)
        exact = .75*np.sum(g.mass/m.density)/np.sqrt(5.e-7*2.5e-5)
        assert_allclose(area, exact, rtol=5.e-14)
        assert_allclose((self.ions-y) @ net.members @ (net.nuclei*m.atomic_mass), g.mass.sum())

    def test_depletion_release_and_phase_mixing(self):
        net, m = self.net, self.model
        mass = np.array([[3., 0.], [2., 1.]])
        y, g = jax.jit(dust.seed)(m, net, mass[..., None]*self.ions, np.array([.1, .5]))
        step = jax.jit(dust.react)
        u, h, ir = step(m, net, y, g, 1.e16, 1.e3, 100., cold=1.)
        self.assertTrue((ir[mass > 0.] > 0.).all())
        assert_allclose(ir, (y-u) @ net.binding, rtol=1.e-14)
        assert_allclose(u @ net.members + dust.solid(m, net, h), y @ net.members + dust.solid(m, net, g))
        self.assertTrue((u >= 0.).all())
        # Mix the two phases with identical weights for every inventory.
        def mix(x):
            return .4*x[0]+.6*x[1]

        u, h = mix(u), dust.GrainState(*map(mix, h))
        v, empty, ir = step(m, net, u, h, 1.e16, 1., 1.e7)
        assert_allclose(v @ net.members, mix(mass)[..., None]*np.ones(len(net.nuclei))*1.e36)
        assert_array_equal(empty.mass, 0.)
        assert_array_equal(empty.number, 0.)
        assert_array_equal(ir, 0.)
        assert_array_equal(u[:, net.electrons > 0.], v[:, net.electrons > 0.])

    def test_carbon_only(self):
        with self.assertRaises(ValueError):
            dust.mixture(hydrogen())
        # Remove Si from the available elemental budget.
        net = self.net._replace(nuclei=self.net.nuclei*[1, 1, 1, 1, 0, 1])
        m = dust.mixture(net, optics=self.optics, sizes=[1.e-5], depletion=1.)
        y, g = dust.seed(m, net, self.ions)
        assert_array_equal(m.material, [0])
        assert_array_equal(y[:2], self.ions[:2])
        assert_allclose(g.mass, [1.e36*net.nuclei[1]*m.atomic_mass[1]])
        assert_allclose((y @ net.members)[1]/1.e36, 0., atol=1.e-15)

    def test_radiation_heat_work_and_ir(self):
        net, m = self.net, self.model
        edge = np.linspace(0., 1.e20, 5)
        grid = gas.grid(edge, edge[1])
        mass = grid.volume / net.nuclei[0]  # nH = 1
        _, g = dust.seed(m, net, mass[:, None]*self.ions/1.e36)
        k = dust.opacities(m, g).absorption/grid.volume[:, None]
        stars = np.array([1.e50, 1.e49, 0., 0.])
        light = rays.transport(rays.chords(edge, edge), k, grid.source[:, None]*stars, 0.*stars)
        absorbed = k*light.path*net.photon
        flux = light.path/grid.volume[:, None]
        work = 1.e8*(k*light.radial) @ (net.photon/rays.C)
        T = np.array([1.e3, 1.e3, 1.e7, 1.e7])
        ne = np.array([.01, .01, 1., 1.])
        heat, ir = jax.jit(dust.exchange)(m, g, absorbed, flux, ne, 1., T, work)
        assert_allclose(heat+ir+work, absorbed.sum(-1), rtol=1.e-12)
        assert_allclose((heat+ir+work).sum(), (stars-light.escaped) @ net.photon, rtol=1.e-12)
        self.assertTrue((ir > 0.).all())
        self.assertGreater(heat[0], 0.)
        self.assertLess(heat[-1], 0.)
