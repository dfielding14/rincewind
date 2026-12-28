"""Within-cloud collision rates, size redistribution and separate element budgets."""

import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import quad

from dust_inputs import plasma
from rincewind import dust, radhydro as rh
from rincewind.clouds import Clouds
from rincewind.dust import pairs
from rincewind.radhydro import grain_pairs
from rincewind.radiation.atoms import K_B


def mixture(sizes, area=False):
    net = plasma()
    k = np.zeros((1, 2, len(net.photon)))
    return dust.mixture(net, sizes=sizes, mixing=True, track_area=area, cooling=0., sticking=0.,
                        optics=dust.Optics([1.e-5], k, k, k))


class GrainPairs(unittest.TestCase):
    def test_brownian_sticking_and_overflow(self):
        model = mixture([2.e-6])
        m = (4*np.pi/3)*model.density*model.size**3
        start = dust.grains(model, m)
        dt = 1.e7
        end, book = dust.collide(model, start, dt, 1., 100.)
        # No mixed-material aggregates. Each identical pair removes one
        # grain, even when the product grows beyond the last boundary.
        hits = .5*dt*np.pi*(2.*model.size)**2*np.sqrt(16.*K_B*100./(np.pi*m))
        assert_allclose(1.-end.number, hits, rtol=2.e-13)
        assert_allclose(book.coagulated/m, hits, rtol=2.e-13)
        assert_allclose(end.mass, start.mass, rtol=2.e-14)
        assert_array_equal(book.unresolved, 0.)
        self.assertTrue(np.all(dust.radius(model, end) > model.size))

    def test_fragment_power_law_per_bin(self):
        model = mixture(np.geomspace(1.e-7, 2.e-5, 15), area=True)
        cut = 1.3e-7
        # Sub-cutoff products, partial and full intervals, and overflow.
        h = np.geomspace(.2*cut, 400.*cut, len(model.size))
        mass, n, area, loss = jax.jit(pairs._fragments)(
            model, h[:, None]**3, np.ones((h.size, 1)), cut**3)
        M, N, A = np.zeros((3, mass.size))
        for top, kind in zip(h, model.material):
            low = .01*top
            if top <= cut:
                continue
            edge = np.clip(np.r_[model.edges[:-1], np.inf], max(cut, low), top)
            keep = model.material == kind
            w = 1./(top**.7-low**.7)
            M[keep] += w*np.diff(edge**.7)
            N[keep] -= (.7/2.3)*w*np.diff(edge**-2.3)/((4.*np.pi/3)*model.density[keep])
            A[keep] -= (.7/.3)*w*np.diff(edge**-.3)*.75/model.density[keep]
        assert_allclose(mass, M, rtol=3.e-13)
        assert_allclose(n, N, rtol=3.e-13)
        assert_allclose(area, A, rtol=3.e-13)
        assert_allclose(np.sum(mass)+np.sum(loss), h.size, rtol=3.e-14)

        upper = np.full((h.size, 1), np.nextafter(cut**3, np.inf))
        mass, n, area, _ = jax.jit(pairs._fragments)(model, upper, np.ones_like(upper), cut**3)
        self.assertGreater(mass.sum(), 0.)
        assert_allclose(n*(4.*np.pi/3)*model.density*cut**3, mass, rtol=3.e-14)
        assert_allclose(n*np.pi*cut**2, area, rtol=3.e-14)

    def test_merger_of_a_spread_in_sizes(self):
        lo, hi = 1.e-6, 2.e-6
        model = mixture([lo, hi, 2*hi], area=True)
        n = np.zeros_like(model.size)
        n[1] = 1.
        m = (4.*np.pi/3.)*model.density[1]*(lo**3+hi**3)/2.
        # Equal numbers at the two ends of the second graphite interval.
        square = .5*(lo**2+hi**2)
        state = dust.AreaState(n*m, n, np.pi*n*square)
        dt = 1.e7
        end, _ = dust.collide(model, state, dt, 1., 100.)
        cross = 2.*np.pi*(square+(.5*(lo+hi))**2)
        hits = .5*dt*cross*np.sqrt(16.*K_B*100./(np.pi*m))
        assert_allclose(1.-end.number.sum(), hits, rtol=2.e-13)
        assert_allclose(end.mass.sum(), m, rtol=2.e-14)
        self.assertLess(end.area.sum(), state.area.sum())
        maximum = np.pi*end.number*dust.radius(model, end)**2
        self.assertTrue(np.all(end.area <= maximum*(1.+2.e-14)))

        # A point at the same mean volume gives a larger contact area.
        a = ((lo**3+hi**3)/2.)**(1./3.)
        mono = state._replace(area=np.pi*n*a**2)
        after, _ = dust.collide(model, mono, dt, 1., 100.)
        hits *= 4.*np.pi*a*a/cross
        assert_allclose(1.-after.number.sum(), hits, rtol=2.e-13)
        assert_allclose(after.area.sum()/mono.area.sum(), 1.+hits*(2.**(2./3.)-2.))

    def test_speed_distribution_above_each_material_threshold(self):
        model = mixture([1.e-5])
        m = (4.*np.pi/3)*model.density*model.size**3
        st, sigma = .02, 6.e5
        _, fast, fraction = jax.jit(pairs._contacts)(
            model, model.size, m, np.ones(2), 1., 0., sigma, np.full(2, st), 1.)
        # Integrate independently over speed / c for equal Stokes numbers.
        c = sigma*np.sqrt(4.*1.6**2*st/2.6)
        for i, (v, pressure) in enumerate([(1.2e5, 4.e10), (2.7e5, 3.e11)]):
            j = 1-i
            Q = pressure/(2.*model.density[i])
            area = np.pi*model.size.sum()**2

            def flux(x):
                energy = .5*(c*x)**2*m[j]/m.sum()
                return x**3*np.exp(-x*x)*energy/(energy+Q)

            exact = area*(4.*c/np.sqrt(np.pi))*quad(flux, v/c, np.inf)[0]
            estimate = np.sum((fast*fraction)[:, i, j])
            self.assertLessEqual(estimate, exact)
            assert_allclose(estimate, exact, rtol=.015)

    def test_empty_and_disabled_phases(self):
        model = mixture([5.e-7, 1.e-5])
        state = dust.grains(model, np.array([[1., 2., 0., 0.], [0., 0., 0., 0.]]))
        law = dust.Collisions(sticking=0., shattering=0.)
        after, result = dust.collide(model, state, 1.e9, np.array([1.e16, 0.]), 100., law=law)
        assert_array_equal(after, state)
        assert_array_equal(result.change, 0.)
        with self.assertRaisesRegex(ValueError, "mixing"):
            dust.collide(model._replace(edges=None), state, 1., 1., 100.)
        with self.assertRaises(ValueError):
            dust.Collisions(cutoff=0.)

    def test_many_small_craters_cross_a_bin_edge(self):
        model = mixture([1.e-7, 1.e-5, 2.e-5])
        a = model.size.copy()
        a[-1] = 1.00000001e-5
        n = np.array([1., 0., 0., 0., 0., 1.e-6])
        m = (4*np.pi/3)*model.density*a**3
        start = dust.grains(model, n*m, a)
        st = [0., 0., 0., 0., .005, .005]

        def step(s, dt):
            return dust.collide(model, s, dt, 1., 0., sigma=1.e6, stokes=np.array(st))

        # A silicate meets hundreds of tiny graphite grains. Moving the
        # entire remnant for every weak crater would exhaust this cohort.
        end, book = step(start, 8.e6)
        self.assertLess(book.change, .1)
        self.assertGreater(end.number[-2], 0.)
        self.assertGreater(book.ejected[-1], 0.)
        self.assertGreater(book.unresolved[0], 0.)
        assert_allclose((end.mass+book.unresolved) @ model.nuclei, start.mass @ model.nuclei)
        mid, first = step(start, 4.e6)
        _, second = step(mid, 4.e6)
        assert_allclose(first.ejected.sum()+second.ejected.sum(), book.ejected.sum(), rtol=.01)
        long, limited = step(start, 8.e13)
        self.assertGreater(limited.change, 1.)
        self.assertTrue(np.all(long.mass >= 0.) and np.all(long.number >= 0.))
        assert_allclose((long.mass+limited.unresolved) @ model.nuclei,
                        start.mass @ model.nuclei, rtol=2.e-14)

    def test_stokes_and_tracer(self):
        s = np.array([1.e-7, .03, .5, 3.])
        b = np.minimum(1., 1.6*s)
        assert_allclose(pairs._cascade(s, 0.), s/(1.+s)+2.*b*b/(b+s))
        assert_allclose(pairs._cascade(s, s), 2.*b*b/(b+s))
        self.assertEqual(pairs._cascade(0., 0.), 0.)
        model = mixture([1.e-5])
        state = dust.grains(model, np.ones(2))
        V, L, T = 1.e6, 1.e19, 50.
        st = dust.stokes(model, state, V/np.sqrt(3.), L, T, 100., 10., 1.)
        w = V*np.sqrt((128./(27.*np.pi))*pairs._cascade(st, 0.))
        t = dust.drift.stopping_time(model.size, model.density, 100., T, w, nHe=10., ne=1.)
        assert_allclose(st, t*V/L, rtol=1.e-5)

    def test_wind_limits_processing_and_bin_transfers(self):
        mass = np.array([[1., 0.]])
        # A small crater can move many large grains to an adjacent bin.
        data = pairs.Processing(0.*mass, .03*mass, .005*mass, np.array([.6]))
        change = grain_pairs._change(mass, data, .1)
        assert_allclose(change, .06)
        # Reject a clipped phase and a rapidly depleted donor.
        assert_allclose(grain_pairs._change(mass, data._replace(change=1.5), .1), .15)
        assert_allclose(grain_pairs._change(mass, data._replace(ejected=.2*mass), .1), .205)

    def test_cloud_layers_return_neutral_atoms_before_chemistry(self):
        net = plasma()
        x = (net.electrons == 0.).astype(float)
        x[:2] = [.96, .04]
        medium = rh.Medium(clouds=Clouds(0., 0., 1.e29, 8.e10),
                           dust=mixture([1.e-6, 1.e-5], area=True), layers=2, cloud_ions=tuple(x),
                           grain_collisions=dust.Collisions(plasma=True),
                           internal=rh.CloudTurbulence(1.e6))
        w = rh.Wind([0., 1.e18, 2.e18], 1.e18, net, medium=medium, self_light=False)
        s = w.initial(1., 2.e6, ions=(net.electrons == 0.),
                      clouds=rh.CloudSeed(1.e-25, temperature=4500.))
        end = w.advance(s, 1.e9)
        ledger = w.transfers(end)
        before = ledger['dust_initial'][1]
        loss = ledger['dust_unresolved']
        assert_array_equal(loss[0], 0.)
        self.assertTrue(np.all(loss[1] > 0.) and np.all(ledger['dust_ejected'][1] > 0.))
        assert_allclose(ledger['dust_eroded'][1], loss[1], rtol=1.e-10)
        fields = w.phases(end)
        self.assertTrue(np.all(fields['grain_area'][:, 1:] > 0.))
        assert_allclose(fields['elements']/fields['mass'][..., None], 1., rtol=2.e-12)
        err = w.residuals(end)
        assert_allclose(err['dust_mass']/before, 0., atol=2.e-13)
        assert_allclose(err['energy']/s.initial[2], 0., atol=2.e-13)
