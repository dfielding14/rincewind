"""Donor fractions, postshock enthalpy and shared inventories during capture."""

from dataclasses import replace
from math import erfc, sqrt
from statistics import NormalDist
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from rincewind import cloud_ratios, clouds, radhydro as rh
from rincewind.cloud_laws import CloudTail
from rincewind.physics import Cooling, GAMMA
from rincewind.radhydro import capture, grain_budget, grain_passage, reacting
import test_grain_passage as passage


class CaptureRatios(unittest.TestCase):
    def test_stretched_mass_ratios(self):
        n, sigma = 16, 1.3
        model = rh.MixingRatios.lognormal
        default = model(sigma, n)
        self.assertEqual(default, model(sigma, n, stretch=1.))
        for stretch in (.5, 1.5, 12.):
            bins = model(sigma, n, stretch=stretch)
            h, c = np.array(bins.hot), np.array(bins.cold)
            assert_allclose(h, c[::-1], rtol=1.e-13)
            assert_allclose([c.sum(), c @ (h/c)], [1., 1.], rtol=1.e-14)
            z = stretch*NormalDist().inv_cdf(1.-1./n)
            assert_allclose(c[-1], .5*erfc((z+.5*sigma)/sqrt(2.)), rtol=1.e-14)
            self.assertTrue(np.all(np.diff(h/c) > 0.))
            if stretch > 1.:
                self.assertGreater(h[-1]/c[-1], default.hot[-1]/default.cold[-1])
        for stretch in (0., -1., np.inf, np.nan, 100.):
            with self.assertRaisesRegex(ValueError, "stretch"):
                model(sigma, n, stretch=stretch)

        # The wind-weighted mean is sensitive to the rare high ratios.
        def moment(bins):
            return np.sum(np.square(bins.hot)/bins.cold)
        expected = np.exp(sigma**2)
        estimated = moment(model(sigma, n, stretch=1.5))
        self.assertLess(abs(estimated-expected), abs(moment(default)-expected))

    def setUp(self):
        self.q = np.tile([1., 0., 100., 1.], (3, 1))
        self.q[:, 1] = np.array([.5, 6., -6.])*np.sqrt(GAMMA*100.)
        self.C = np.tile([400.*np.pi/3., 0., 0., 0., 1.], (3, 1))
        self.model = clouds.Clouds(0., 0., 1., 1., f_cool=1., f_mix=1.,
                                   law=CloudTail(postshock=True))

    def test_donor_density(self):
        s = clouds.local(self.q, self.C, self.model, None, retained_mass=self.C[:, 0])
        # Same pressure, no turbulent support and no shock.
        for basis in ("enthalpy", "density", "surface_density"):
            law = CloudTail(donor_ratio=basis)
            assert_allclose(cloud_ratios.hot_fraction(s, replace(self.model, law=law)), 1./11.)

        # Give the material at the surface a lower density than the mean.
        s = clouds.local(self.q, self.C, self.model, None, retained_mass=self.C[:, 0],
                         cloud_density=(25., 4.))
        for basis, root in (("density", 5.), ("surface_density", 2.)):
            law = replace(self.model.law, donor_ratio=basis, annuli=4, shock_pressure=True)
            model = replace(self.model, law=law)
            f, b, pressure = cloud_ratios.blends(s, model)
            self.assertEqual(f.shape, (4, 3))
            assert_allclose(f, 1./(1.+root))
            self.assertTrue(b[-1, 1] < 1. and pressure[-1, 1] > s.pressure[1])
            copy = clouds.Clouds.from_run({"cloud_"+k: v for k, v in model.metadata().items()})
            self.assertEqual(copy.law, law)
        with self.assertRaisesRegex(ValueError, "donor_ratio"):
            CloudTail(donor_ratio="pressure")

    def test_postshock_peak(self):
        s = clouds.local(self.q, self.C, self.model, None, retained_mass=self.C[:, 0])
        b = cloud_ratios.speed_ratio(s, self.model.law)
        f = cloud_ratios.hot_fraction(s, self.model)
        assert_allclose(b, [1., 13./48., 13./48.])
        hot = 100.+.2*(1.-b*b)*s.slip**2
        assert_allclose(f, 1./(1.+np.sqrt(hot)))
        peak = np.sqrt(hot)+.2*f*(1.-f)*(b*s.slip)**2
        assert_allclose(peak[1:], 37.20, atol=.01)
        # Compare the measured rate to the constant-loss cooling integral.
        t = 2.5*(peak**2-1.)/(2.*100.)
        expected = self.model.law(s._replace(inv_capture=1./t), self.model, None)
        actual = self.model.law(s, self.model, Cooling.power_law(1., 0., 1.))
        assert_allclose(actual, expected)

    def test_one_stalled_path(self):
        ratios = rh.MixingRatios(cold=(.75, .25), hot=(.1, .9))
        law = replace(self.model.law, ratios=ratios)
        model = replace(self.model, law=law)
        def measure(cfg, rate):
            return clouds.rates(self.q, self.C, cfg, None, retained_mass=self.C[:, 0],
                                fields=lambda s: dict(inv_capture=rate))
        good = measure(self.model, .01)
        stalled = measure(self.model, 0.)
        both = measure(model, np.array([[.01], [0.]]))
        assert_allclose(both.grow, .1*good.grow)
        assert_allclose(both.loss, .75*good.loss+.25*stalled.loss)
        assert_allclose(both.drag, good.drag)
        restored = clouds.Clouds.from_run({"cloud_"+k: v for k, v in model.metadata().items()})
        self.assertEqual(restored, model)
        with self.assertRaisesRegex(ValueError, "slip_heat"):
            rh.Medium(clouds=model)
        with self.assertRaises(ValueError):
            CloudTail(ratios=rh.MixingRatios(cold=(1., 0.), hot=(0., 1.)))

    def test_oblique_shocks_on_a_round_head(self):
        law = CloudTail(postshock=True, annuli=4, shock_pressure=True)
        model = replace(self.model, law=law)
        s = clouds.local(self.q, self.C, model, None, retained_mass=self.C[:, 0])
        f, speed, pressure = cloud_ratios.blends(s, model)
        hot, cold = cloud_ratios.weights(s, law)
        assert_allclose(hot, cold)
        assert_allclose(hot.sum(0), 1.)
        assert_allclose(hot[0], [1., 1./36., 1./36.])
        p = pressure/s.pressure
        mean = 1.+5./8.*36.*(35./36.)**2
        assert_allclose((hot*p).sum(0), [1., mean, mean])
        # Density jump from Rankine-Hugoniot, independent of incidence angle.
        compression = (4.*p+1.)/(p+4.)
        T = 100.*p/compression
        assert_allclose(f, 1./(1.+np.sqrt(T)))
        assert_allclose(T-100., .2*s.slip**2*(1.-speed**2), atol=1.e-12)
        curve = Cooling.power_law(1., 0., 1.)
        a = law(s, model, curve)
        b = self.model.law(s, self.model, curve)
        assert_allclose(np.asarray(a)[:, 0], np.asarray(b)[:, 0])
        self.assertGreater(a.grow[1], 0.)
        for options in (dict(shock_pressure=True), dict(annuli=0), dict(annuli=4),
                        dict(postshock=True, annuli=2, ratios=rh.MixingRatios.lognormal(1., 2))):
            with self.assertRaises(ValueError):
                CloudTail(**options)

    def test_equal_fractions_recover_single_blend(self):
        for post in (False, True):
            def calc(n):
                law = CloudTail(postshock=post, ratios=rh.MixingRatios.lognormal(0., n))
                model = replace(self.model, law=law)
                return clouds.rates(self.q, self.C, model, Cooling.power_law(.1, -.5, 1.),
                                    retained_mass=self.C[:, 0])

            assert_allclose(calc(4), calc(1), rtol=1.e-13)

    def test_shared_passages(self):
        supplied, remaining = np.ones((3, 1)), np.full((3, 1), 2.)
        shares = np.array([.3, .7])[:, None, None]
        ratio = np.array([4., 2.])[:, None, None]
        cycles = np.array([.2, .1])[:, None, None]
        pairs = jax.jit(grain_passage._path_pairs)
        hot, cold, peak = pairs(supplied, remaining, ratio, cycles, 1., shares)
        assert_allclose((hot/cycles).sum(), 1.)
        self.assertTrue(((cold/cycles).sum(0) < remaining).all())
        assert_allclose(cold.sum(0), peak*remaining)
        hot, cold, peak = pairs(supplied, remaining, ratio, 50.*cycles, 20., shares)
        self.assertTrue((peak > 1.).all())  # The caller must retry with a smaller step.
        assert_allclose(cold.sum(0), remaining)
        assert_allclose(cold, ratio*hot)

    def test_unsampled_heat_keeps_its_own_spectrum(self):
        law = replace(self.model.law, ratios=rh.MixingRatios.lognormal(1.3, 2))
        model = replace(self.model, law=law)
        s = clouds.local(self.q, self.C, model, None, retained_mass=self.C[:, 0],
                         fields=lambda s: dict(inv_capture=1.))
        p = SimpleNamespace(plasma=SimpleNamespace(photon=(1., 1.)))
        opt = SimpleNamespace(medium=SimpleNamespace(clouds=model))
        # Equal-energy bands, with harder emission from hotter blends.
        def color(p, opt, s, full, partial, blend):
            f = blend.hot
            return jnp.stack((1.-f, f), -1), 0.

        share = law.shares(s)
        f = cloud_ratios.hot_fraction(s, model)
        spent = share.at[1].set(0.)  # Only the hotter trajectory stalled.
        emitted = jnp.zeros((*share.shape, 2)).at[..., 0].set(spent)
        with patch.object(capture, "_spectrum", color):
            light = reacting._light(p, opt, s, 1., .2, spent, emitted)
        assert_allclose(light[0, :, 1], share[1]*f[1])
        assert_allclose(light[1, :, 1], .2*(share*f).sum(0))
        assert_allclose(light[0].sum(-1), 1.)

    def test_dust_and_light_in_a_wind(self):
        ratios = rh.MixingRatios.lognormal(1.3, 4)
        law = CloudTail(ratios=ratios, cooling_fraction=.98)
        w, start = passage.Passages().wind(law=law)
        medium = w.options.medium
        model = replace(medium.clouds, law=replace(law, postshock=True))
        opt = replace(w.options, medium=replace(medium, slip_heat=1., clouds=model))
        final, emitted, change = passage.step(w.inputs, opt, start, 1.e10)
        self.assertLess(change, 1.)
        powers = final.medium.interface@w.inputs.plasma.photon
        self.assertGreater(powers.sum(), 0.)
        self.assertLess(powers.sum()*1.e10, emitted)
        residual = grain_budget.residual(w.inputs, final.medium)
        inventory = grain_budget.inventory(w.inputs, start.medium)
        assert_allclose(residual/inventory, 0., atol=2.e-13)
        losses = w.transfers(final)["dust_capture_eroded"]
        self.assertTrue((losses > 0.).all())
        phases = w.phases(final)
        assert_allclose(phases["elements"]/phases["mass"][..., None], 1., rtol=2.e-13)

    def test_instantaneous_rates(self):
        law = CloudTail(ratios=rh.MixingRatios.lognormal(.8, 3))
        w, state = passage.Passages().wind(law=law)
        local, rate = rh.cloud_rates(w, state)
        self.assertEqual(local.inv_capture.shape, (3, 2, 2))
        assert_allclose(law.shares(local).sum(0), 1.)
        times = rh.capture_times(w, state, 0, stream=1, path=1)
        front, = rh.shear_layers(w, state, 0, stream=1, path=1)
        assert_allclose(front.light.sum(), 1.)
        self.assertGreater(front.wind_time, 0.)
        self.assertGreater(front.temperature.max(), 1.e6)
        with self.assertRaises(ValueError):
            rh.shear_layers(w, state, 0, composition=2.)
        assert_allclose(times.pulse*local.inv_capture[1, 1, 0], 1., rtol=1.e-10)
        self.assertLessEqual(times.isotropic, times.pulse*(1.+1.e-10))
        with self.assertRaises(IndexError):
            rh.capture_times(w, state, 0, path=3)
        dt = 1.e4
        end, _, _ = passage.step(w.inputs, w.options, state, dt)
        book = w.transfers(end)
        assert_allclose(dt*rate.grow.sum(), book["growth"], rtol=1.e-6)
        assert_allclose(dt*rate.loss.sum(), book["shedding"], rtol=1.e-6)

    def test_low_density_return_time_scales_with_oblique_pressure(self):
        w, state = passage.Passages().wind(law=CloudTail())
        s, _ = rh.cloud_rates(w, state)
        fields = jax.jit(capture.fields, static_argnames="opt")
        rates = []
        for compressed in (False, True):
            law = CloudTail(postshock=True, annuli=3, shock_pressure=compressed)
            gas = replace(w.options.medium.clouds, law=law)
            opt = replace(w.options, medium=replace(w.options.medium, clouds=gas, slip_heat=1.))
            rates.append(fields(w.inputs, opt, s)["inv_capture"])
        p = cloud_ratios.blends(s, gas).pressure/s.pressure
        self.assertGreater(p.max(), 1.)
        self.assertTrue(np.all(rates[0] > 0.))
        assert_allclose(rates[1]/rates[0], p, rtol=1.e-12)
