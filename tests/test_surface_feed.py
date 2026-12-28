"""Bounds on the birth of moving, radiating mixtures."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose

from dust_inputs import plasma
from rincewind import dust, radhydro as rh
from rincewind.cascade import Cascade
from rincewind.clouds import Clouds, Sizes
from rincewind.geometry import Flared
from rincewind.radhydro import surface_feed


class SurfaceFeedTests(unittest.TestCase):
    def test_reacting_dusty_wind_in_a_tube(self):
        R = 1.e18
        clouds = Clouds(0., 0., Sizes([1.e29, 1.e28, 1.e28], [1., 0., 0.]), 8.e11)
        mixing = rh.StrippedGas(surface=rh.SurfaceFeed(), support=.2, stirring=.3,
                                ratios=rh.MixingRatios.lognormal(1., 2))
        net = plasma()
        motion = Cascade(.1, R/2., mixing=.15, separate_wakes=True, flux_memory=True)
        medium = rh.Medium(clouds=clouds, layers=2, stripped=mixing, turbulence=motion,
                           internal=rh.CloudTurbulence(2.e5), stress=rh.WakeStress(.8, 4.),
                           dust=dust.mixture(net, sizes=2), ambient_dust=.1)
        wind = rh.Wind(np.linspace(0., 2.*R, 5), R, net, medium=medium, photons=1.e41,
                       self_light=True, tube=8, geometry=Flared(R, 5.*R, omega=np.pi))
        seed = rh.CloudSeed([[1.e-25], [0.], [0.]], velocity=1.e6, temperature=1.e3)
        start = wind.initial(.1, 1.e6, 5.e7, ions=(net.electrons == 0.),
                             eddies=(3.e6, .1*R), clouds=seed)
        rates = rh.stripped_rates(wind, start)
        hot, cold = rates["entrained"].sum(0), rates["stripped"].sum(0)
        power = .5*(hot/(hot+cold))*cold*(5.e7-1.e6)**2
        assert_allclose((rates["slip_energy"]+rates["drift_energy"]).sum(0), power)
        self.assertTrue(np.all(rates["direct"] <= rates["entrained"]))
        self.assertTrue(np.all(rates["drift_energy"] > 0.))
        end = wind.advance(start, 1.e7)
        x = wind.transfers(end)
        for field in ('stripped', 'entrained', 'slip_energy', 'internal_drive', 'stirring'):
            self.assertTrue(np.all(x['parcel_'+field] > 0.))
        self.assertTrue(np.all(x["parcel_stirring"] < .3*x["parcel_slip_energy"]))
        budget = wind.residuals(end)
        for i, k in enumerate(("mass", "momentum", "energy")):
            assert_allclose(budget[k]/start.initial[i], 0., atol=1.e-10)
        assert_allclose(budget["photons"]/end.photons.sum(), 0., atol=1.e-10)
        assert_allclose(budget["dust_mass"]/x["dust_initial"], 0., atol=1.e-10)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"gust.npz"
            wind.save(end, path)
            a = wind.advance(end, 2.e7)
            b = wind.advance(wind.resume(path), 2.e7)
            for p, q in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
                np.testing.assert_array_equal(p, q)
        with self.assertRaisesRegex(ValueError, "no prompt capture"):
            replace(medium, stripped=replace(mixing, capture=.2))

    def test_anisotropic_wake(self):
        feed = rh.SurfaceFeed()
        directions = np.array([0., 1./3., 1.])
        # A purely axial or purely transverse wake cannot supply
        # random motions along every axis.
        KL = np.tile([1., 0., 3., 0.], (3, 1))
        variance, speed = feed.support(1., 10., KL, directions)
        assert_allclose(variance, (2./3.)*np.array([1., 4., 1.]))
        assert_allclose(speed, 10./3.+np.array([9., 6., 18.]))

    def test_spherical_supply_and_thrust(self):
        mach = np.array([.8, 1., 1.1, 2., 3., 30.])
        free = np.maximum(0., 1.-1./mach**2)
        for n in (2, 3, 5, 9):
            mu, area = surface_feed._angles(mach**2, n)
            assert_allclose(area.sum(0), 1.)
            assert_allclose(4.*(area*mu).sum(0), free)
            if n >= 5:
                # A normal pressure increase acts along the local normal.
                shock = .75*np.maximum(0., mu**2-1./mach**2)
                assert_allclose(4.*(area*shock*mu).sum(0), .375*free**2, atol=1.e-14)

    def test_joint_normal_and_tangential_load(self):
        mu = np.linspace(0., 1., 51)
        P = .5*mu**2
        stress = np.array([0., .01, .1, .3, 1.])[:, None]
        load = surface_feed._traction(mu, P, stress)
        missing = np.maximum(0., load*mu-P)
        total = np.sqrt(load**2*(1.-mu**2)+missing**2)
        assert_allclose(total, np.broadcast_to(stress, total.shape), atol=1.e-15)
        assert_allclose(load[:, 0], stress[:, 0])
        assert_allclose(load[:, -1], P[-1]+stress[:, 0])

    def test_spread_of_mixtures_keeps_energy(self):
        feed = rh.SurfaceFeed()
        c = Clouds(0., 0., 1., 1., f_mix=1., f_cool=1., c_drag=1.)
        r = np.sqrt([1., 20., 1000.])
        u, sigma = np.array([0., -1.5, 3.]), .1
        def trial(x):
            return feed.offer(c, x, r*r, 1., u, sigma**2, (sigma/r)**2, 10.)
        single = trial(rh.MixingRatios())
        wide = rh.MixingRatios.lognormal(2., 5)
        multi = trial(wide)
        h, k = wide.weights(1)
        fraction = h/(h+r*k)
        w = (h+r*k)/(1.+r)
        mean = (w*fraction).sum(0)
        variance = (w*(fraction-mean)**2).sum(0)
        assert_allclose(single.coupling, 1.-mean)
        assert_allclose(multi.coupling+variance/mean, 1.-mean)
        assert_allclose(multi.cloud, multi.wind*r)
        self.assertTrue(np.all(multi.wind >= single.wind))
        # Momentum admitted directly, plus drag, fits through the disk.
        self.assertTrue(np.all(4.*multi.direct+.5*np.abs(u) <= np.abs(u)))
        unmixed = trial(rh.MixingRatios(cold=(1., 0.), hot=(0., 1.)))
        assert_allclose(unmixed.coupling, 0.)
        self.assertTrue(np.all(unmixed.wind >= multi.wind))
        self.assertGreater(float(unmixed.wind[0]), 0.)

    def test_area_bound_on_stirring_power(self):
        rng = np.random.default_rng(901)
        slip = np.exp(rng.uniform(-2., 5., 100))
        thermal = np.exp(rng.uniform(-6., 4., 100))
        chi = np.exp(rng.uniform(1., 7., 100))
        c = Clouds(0., 0., 1., 1., f_mix=1., f_cool=1., c_drag=1.)
        for groups in (rh.MixingRatios(), rh.MixingRatios.lognormal(3., 4)):
            cfg = rh.SurfaceFeed()
            q = cfg.offer(c, groups, chi, 1., slip, thermal, thermal/chi, slip)
            stress = cfg.correlation*thermal
            load = q.wind*slip*q.coupling
            rim = 1./np.maximum(1., slip)
            sphere = .5*(1.+rim+np.arccos(rim))
            self.assertTrue(np.all(load <= stress*sphere*(1.+1.e-10)))
            self.assertTrue(np.all(load*q.tangential <= stress*(1.+1.e-10)))

    def test_velocity_quadrature_and_kinetic_upper_bound(self):
        fine = rh.MixingRatios.lognormal(1.5, 128, stretch=2.5)
        def moments(g, f):
            h = f*np.asarray(g.hot)
            m = h+(1.-f)*np.asarray(g.cold)
            return [m @ (h/m)**k for k in range(6)]
        for f in (.002, .02, .5, .999):
            few = fine.compress(3, hot_fraction=f)
            assert_allclose(moments(few, f), moments(fine, f), rtol=1.e-12)
            for changed in (.01, .03, .1, .99):
                # Even away from the chosen fraction the compressed
                # model cannot overestimate the surviving velocity spread.
                self.assertLessEqual(moments(few, changed)[2],
                                     moments(fine, changed)[2] + 1.e-13)
        with self.assertRaisesRegex(ValueError, "fraction"):
            fine.compress(3, hot_fraction=0.)
        with self.assertRaisesRegex(ValueError, "identical|distinct"):
            rh.MixingRatios.lognormal(0., 8).compress(3, hot_fraction=.5)

    def test_velocities_at_multiple_donor_ratios(self):
        fine = rh.MixingRatios.lognormal(1.4, 256, stretch=2.)

        def moments(r, f):
            h = f*np.asarray(r.hot)
            mass = h + (1.-f)*np.asarray(r.cold)
            return [mass @ (h/mass)**k for k in (2, 3)]

        sites = (.005, .02, .3, .98)
        for anchors in (sites, sites[::-1]):
            few = fine.compress(5, hot_fraction=anchors)
            for f in sites:
                assert_allclose(moments(few, f), moments(fine, f),
                                atol=1.e-14, rtol=2.e-11)
            for f in np.geomspace(.0005, .99, 47):
                self.assertLessEqual(moments(few, f)[0], moments(fine, f)[0]+1.e-13)
        for bad in ((), (.2, .1, .05), (.01, np.nan)):
            with self.assertRaisesRegex(ValueError, "fraction"):
                fine.compress(3, hot_fraction=bad)
