"""Transport in grain radius and steady injection of fresh grains."""

import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from dust_inputs import plasma
from rincewind import dust
from rincewind.dust.sizes import translate


class MixedSizes(unittest.TestCase):
    def setUp(self):
        k = np.zeros((1, 2, 4))
        self.net = plasma()
        self.model = dust.mixture(self.net, optics=([1.e-5], k, k, k),
                                  mixing=True, depletion=1.)

    def test_underflowed_mass_has_zero_area(self):
        m = self.model
        g = dust.GrainState(np.zeros_like(m.size), np.full_like(m.size, 1.e-301))
        r, area = jax.jit(dust.surface)(m, g)
        assert_array_equal(r, 0.)
        assert_array_equal(area, 0.)

    def test_linear_distribution(self):
        m = self.model
        lo, hi = m.edges[:-1], m.edges[1:]
        unit = (4*np.pi/3)*m.density

        def integrated(shift):
            # Initially dn/da = a on [0, a_max], exactly representable.
            top = np.maximum(lo, np.minimum(hi, hi[-1]-shift))
            n = (top**2-lo**2)/2 + shift*(top-lo)
            v = (top**5-lo**5)/5 + shift*(top**4-lo**4)/4
            return dust.GrainState(unit*np.tile(v, 2), np.tile(n, 2))

        initial = integrated(0.)
        a, area = jax.jit(dust.surface)(m, initial)
        assert_allclose(area, np.pi*np.tile((hi**4-lo**4)/4, 2))
        assert_allclose(a*area*unit/np.pi, initial.mass)
        for shift in (0., 1.e-7, 7.e-6, 1.e-4):
            reference = integrated(shift)
            moved = jax.jit(translate)(m, initial, -shift)
            for result, expected in zip(moved, reference):
                assert_allclose(result, expected, rtol=3.e-14)

    def test_growth_within_bin(self):
        m = self.model
        # Uniform grain counts between zero and the first seed radius.
        h = m.size[0]
        active = np.arange(len(m.size)) == 0
        g = dust.grains(m, active*1.e-4, h*.25**(1./3.))
        gas = 1.e25*self.net.nuclei  # negligible depletion in one step
        rate = dust.growth(m, gas, 1.e3, 100., 1.)[0]
        new, delta = dust.evolve(m, g, gas, h/rate, 1.e3, 100., 1.)
        # Uniform on [h, 2h]. The third moment increases by 2^4 - 1.
        assert_allclose(new.mass.sum(), 15.*g.mass.sum(), rtol=2.e-14)
        assert_allclose(new.number.sum(), g.number.sum(), rtol=2.e-14)
        assert_allclose(delta @ m.atomic_mass, -14.*g.mass.sum())

    def test_open_box(self):
        # Continuously inject MRN grains and let a well-mixed fraction
        # escape with residence time tau. Compare to all individual ages.
        m = self.model
        tau, nH, T = 3.15576e13, .1, 1.e7
        dose = np.asarray(dust.sputtering(m, nH, T))*tau
        initial = dust.grains(m, m.seed_weight)
        blank = jax.tree.map(np.zeros_like, initial)
        n = 512
        h = 1./n

        def inject(g):
            return jax.tree.map(lambda a, b: a*np.exp(-h/2)-b*np.expm1(-h/2), g, initial)

        def run(model):
            def step(_, g):
                after, _ = dust.evolve(model, inject(g), self.net.nuclei, h*tau, nH, T)
                return inject(after)
            return jax.lax.fori_loop(0, 8*n, step, blank)

        def totals(x):
            return np.asarray(x).reshape(2, -1).sum(axis=-1)

        x, w = np.polynomial.legendre.leggauss(32)
        end = np.minimum(8., m.size/dose)[:, None]
        age = .5*end*(1+x)
        surviving = (1-age*(dose/m.size)[:, None])**3
        ref = totals(initial.mass*(.5*end*np.exp(-age)*surviving @ w))
        ref_count = totals(initial.number*(-np.expm1(-end[:, 0])))
        area = (.5*end*np.exp(-age)*(1-age*(dose/m.size)[:, None])**2 @ w)
        ref_area = totals(initial.number*np.pi*m.size**2*area)
        bins = jax.jit(run)(m)
        unmixed = jax.jit(run)(m._replace(edges=None))
        assert_allclose(totals(bins.mass), ref, rtol=.02)
        assert_allclose(totals(bins.number), ref_count, rtol=.04)
        assert_allclose(totals(dust.surface(m, bins)[1]), ref_area, rtol=.02)
        self.assertLess(totals(unmixed.mass)[1]/ref[1], .7)

    def test_cold_growth_followed_by_erosion(self):
        m, net = self.model, self.net
        ions = (net.electrons == net.weight)*np.array([[0.], [1.e37]])
        gas, initial = dust.seed(m, net, ions, 1.e-5)
        step = jax.jit(dust.react)
        gas, grown, _ = step(m, net, gas, initial, 1.e16, 1.e3, 100., 1.)
        self.assertGreater(dust.radius(m, grown)[1].max(), m.edges[-1])
        gas, eroded, _ = step(m, net, gas, grown, 1.e13, .1, 1.e7)
        self.assertTrue((eroded.mass >= 0.).all())
        assert_array_equal(eroded.mass[0], 0.)
        assert_allclose(gas @ net.members + dust.solid(m, net, eroded), ions @ net.members)

    def test_resolving_small_grains(self):
        def pulse(extra):
            m = dust.mixture(self.net, sizes=8, mixing=True, small_bins=extra,
                             optics=self.model.optics)
            g = dust.grains(m, m.seed_weight)
            # A 5 nm loss cannot destroy any of these seeds.
            def step(_, y):
                return translate(m, y, -5.e-7/128)

            y = jax.lax.fori_loop(0, 128, step, g)
            return y.number.sum()/g.number.sum()
        self.assertLess(pulse(0), .75)
        self.assertGreater(pulse(4), .85)
