"""Bounds on turbulent exchange through a finite cloud interior."""

import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind import radhydro as rh
from rincewind.clouds import Clouds
from rincewind.radhydro import interior, matter


class InteriorTests(unittest.TestCase):
    def test_each_face_bounds_the_total_exchange(self):
        edges = np.array([0., .01, .15, .34, .6, .68, .97, 1.])
        cap = np.array([1., .05, 3., 0., 2., 3.])
        rate = np.asarray(interior.connections(edges[:-1], edges[1:], np.diff(edges), .2, cap))
        self.assertTrue((rate >= 0.).all())
        assert_array_equal(rate, rate.T)
        self.assertGreater(rate[0, 3], 0.)
        for k, bound in enumerate(cap, 1):
            self.assertLessEqual(rate[:k, k:].sum(), bound)


    def test_planar_diffusivity(self):
        # Unit length and speed. Far from boundaries the linear profile
        # must carry unit flux for any spacing in units of the length.
        for spacing in (.5, 1., 10.):
            edge = spacing*np.arange(-64, 65)
            cap = .5*interior.resolution(spacing, 1.)*np.ones(127)
            rate = interior.connections(edge[:-1], edge[1:], np.diff(edge), 1., cap)
            distance = edge[64:-1] - edge[:64, None]
            assert_allclose(np.sum(rate[:64, 64:]*distance), 1., atol=1.e-12)

    def test_pair_matches_exact_decay(self):
        w = np.array([.75, .25])
        rate = np.array([[0., .3], [.3, 0.]])
        F, moved = interior.fractions(rate, w, .8)
        expected = w[::-1]*(-np.expm1(-.8*.3/np.prod(w)))
        assert_allclose(moved, expected)
        assert_allclose(F @ w, w)


    def test_extensive_inventory_and_no_change_without_motions(self):
        law = rh.CloudTurbulence(mixing=.9)
        w = np.array([.6, .05, .3, .04, .01])
        volume = np.array([.1, .06, .03, .25, .56])
        speed = np.array([3., 1., .3, 6., 4.])
        rate = interior.rates(law, w, volume, np.array(2.), speed)
        self.assertGreater(float(rate[0, -1]), 0.)
        for dt in (0., .03, 1.e15):
            F, _ = interior.fractions(rate, w, dt)
            self.assertTrue((F >= 0.).all())
            assert_allclose(F @ w, w, rtol=2.e-15)
            assert_allclose(F.sum(0), 1., rtol=2.e-15)
        speed[1] = 0.
        rate = interior.rates(law, w, volume, np.array(2.), speed)
        assert_array_equal(rate[:2], 0.)


    def test_uniform_pressure_survives_transport(self):
        law = rh.CloudTurbulence(dispersion=1.e5, mixing=1.)
        model = rh.Medium(Clouds(0., 0., 1.e30, 8.e11), layers=(1., 1.),
                          response=.3, internal=law, cloud_ions=(.5, .5))
        w = rh.Wind([0., 1.e18, 2.e18], 1.e18, rh.hydrogen(), medium=model)
        s = w.initial(1., 1.e6, ions=[0., 1.], clouds=rh.CloudSeed([1.e-25, 0.]))
        extra = s.medium
        C, weights = extra.cold, model.layers
        a = matter.layers(C[..., 5:], weights)
        # Put neutral gas inside ionized gas at the same pressure.
        f = np.array([.5, 1.5])
        a = a.at[..., :2].multiply(2.*np.eye(2))
        a = a.at[..., -1].multiply(f)
        extra = extra._replace(cold=C.at[..., 5:].set(a.reshape(C[..., 5:].shape)),
                               cloud_K=extra.cloud_K*f, cloud_V=extra.cloud_V*f)

        q = w.phases(s._replace(medium=extra))
        flux = q["cloud_mixing_rate"][0, 0, 0, 1]
        dt = .1*C[0, 0, 0]/flux
        mixed, change, _ = jax.jit(interior.step, static_argnames="model")(
            w.inputs.grid, s.U, s.ions, extra, model, dt)
        self.assertGreater(float(change), 0.)
        x = matter.layers(mixed.cold[..., 5:], weights)
        assert_allclose(x.sum(-2), a.sum(-2), rtol=1.e-14)
        assert_allclose(x[0, 0, 0, 1]/a[0, 0, 1, 1], -.5*np.expm1(-.4))
        assert_array_equal(x[0, 1], 0.)
        for name in ("cloud_V", "cloud_K"):
            assert_allclose(getattr(mixed, name).sum(-1), getattr(extra, name).sum(-1))
        after = w.phases(s._replace(medium=mixed))
        assert_allclose(after["cloud_pressure"][0], q["cloud_pressure"][0])


    def test_irradiated_dusty_cloud_with_molecular_hydrogen(self):
        from dust_inputs import plasma
        from rincewind import dust, geometry
        from rincewind.radiation.atoms import EV

        net = plasma(np.array([12.4, 18.])*EV)
        net.sigma[0, 1] = 2.8e-18
        net.binding[1] = net.weight[1]*13.6*EV
        grains = dust.mixture(net, sizes=1, pe=0., cooling=0., sticking=0.)
        clouds = Clouds(0., 0., 1.e29, 8.e9, f_mix=0., f_cool=0., c_drag=0.)
        model = rh.Medium(clouds, dust=grains, layers=3, implicit=True,
                          molecular=rh.Molecular(), response=.3,
                          internal=rh.CloudTurbulence(dispersion=1.e5, mixing=1.))
        R = 3.e18
        w = rh.Wind([0., R, 2.*R], R, net, medium=model, photons=[1.e46, 1.e42],
                    geometry=geometry.Flared(R, 2.*R, 1.), tube=4)

        x = (net.electrons == 0.).astype(float)
        x[:2] = 0., 1.
        s = w.initial(.5, 1.e6, ions=x, clouds=rh.CloudSeed(1.e-25, 2.e7, 100.))
        end = w.advance(s, 1.e10)
        q = w.phases(end)
        self.assertGreater(q["nH2"].max(), 0.)
        self.assertGreater(q["cloud_mixing_rate"].max(), 0.)
        r = w.residuals(end)
        assert_allclose(r["dust_mass"]/s.initial[0], 0., atol=2.e-12)
        assert_allclose(r["h2"]/(s.initial[0]*net.nuclei[0]), 0., atol=2.e-12)
        assert_allclose(r["energy"]/s.initial[2], 0., atol=2.e-10)
        assert_allclose(r["internal_energy"]/s.medium.cloud_K.sum(), 0., atol=2.e-12)


    def test_two_jump_time_accuracy_on_unequal_layers(self):
        w = np.array([.5, .3, .2])
        rate = np.array([[0., .2, 0.], [.2, 0., .1], [0., .1, 0.]])
        ratio = np.sqrt(w[:, None]/w)
        generator = (rate - np.diag(rate.sum(0)))/w
        eig, mode = np.linalg.eigh(generator/ratio)
        error = []
        for dt in (.04, .02):
            exact = ((mode*np.exp(dt*eig)) @ mode.T)*ratio
            F, _ = interior.fractions(rate, w, dt)
            self.assertGreater(F[0, 2], 0.)
            error.append(np.max(abs(F - exact)))
        self.assertLess(error[1], .14*error[0])


    def test_flux_through_a_uniform_sphere(self):
        # Correlation length, radius, dispersion and mass are all one.
        # Inside a given path its smallest area is at the inner endpoint.
        law = rh.CloudTurbulence(mixing=1., mixing_length=1.)
        edges = np.linspace(0., 1., 17)
        w = np.diff(edges**3)
        rate = interior.rates(law, w, w, 1., np.ones(16))
        # Integral of r^2 exp(r-0.5) over the inner half radius.
        inner = 1.25 - 2.*np.exp(-.5)
        exact = 1.5*inner*(1. - np.exp(-.5))
        assert_allclose(rate[:8, 8:].sum(), exact, rtol=1.e-5)
