"""A cooling layer partitions its prompt loss among photon bands."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from dust_inputs import plasma
from rincewind.cascade import Cascade
from rincewind.cloud_laws import CloudTail, MixingParcel
from rincewind.clouds import Clouds, Sizes
from rincewind.radhydro import (CloudSeed, Displacement, Medium, StrippedGas, Wind,
                               capture, hydrogen, interface)
from rincewind.radiation.atoms import K_B


class EmbeddedLight(unittest.TestCase):
    def test_empty_stream_and_fractions(self):
        from rincewind.radhydro.irradiance import embedded

        volume = np.array([[[3., 1.]], [[0., 0.]]])
        photons = np.array([[[4.]], [[10.]]])
        assert_allclose(embedded((.5, .25), volume, photons)[0, :, 0], [2., 1., 0., 0.])
        assert_allclose(embedded((0., 0.), volume, photons), 0.)
        clouds = Clouds(0., 0., 1.e28, 1.e12)
        model = Medium(clouds=clouds, layers=2, implicit=True)
        for values in ([.4, .8], [1.], [-1., 0.], [np.nan, 1.], [0., np.inf]):
            with self.assertRaises(ValueError):
                replace(model, interface_sources=values)
        with self.assertRaises(ValueError):
            replace(model, implicit=False, interface_sources=(1., 0.))

    def test_energy_and_return_to_parent(self):
        from rincewind.radhydro import charge, irradiance, matter

        net = hydrogen([13.6, 55., 500.])
        net.bands[:] = net.power[..., None]*np.array([.3, .1])/net.photon
        sizes = Sizes((1.e28, 1.e30), (.5, .5))
        clouds = Clouds(0., 0., sizes, 8.e11, law=MixingParcel(partial_cooling=True))
        model = Medium(clouds=clouds, layers=2, implicit=True, slip_heat=1.,
                       interface_light="path", interface_sources=(.5, .25))
        w = Wind([0., 1.e18, 2.e18], 1.e18, net, medium=model, self_light=True)
        s = w.initial(1., 1.e6, 1.e7, ions=[0., 1.], clouds=CloudSeed(1.e-25, temperature=1.e4))
        end = w.advance(s, 1.e7)
        light = w.phases(end)["interface_by_stream"]
        self.assertGreater(light.sum(), 0.)
        assert_allclose(light.sum(0), end.medium.interface, rtol=1.e-13)
        with TemporaryDirectory() as directory:
            file = Path(directory)/"light.npz"
            w.save(end, file)
            assert_allclose(w.resume(file).medium.interface_by_stream, light)
        err = w.residuals(end)
        assert_allclose(err["energy"]/s.initial[2], 0., atol=1.e-12)
        assert_allclose(err["photons"]/(1.+end.photons.sum(0)), 0., atol=1.e-12)

        # Isolate the embedding step at fixed opacity and ionic populations.
        g = w.grid(end)
        a = matter.phases(g, end.U, end.ions, end.medium, model.layers)
        x = matter.fractions(net, a)
        ne, T = matter.thermal(net, a, x)
        fixed = irradiance.optics(w.inputs, model, a, end.medium)
        args = fixed, x.reshape(-1, len(net.weight)), ne.ravel(), charge.interval(net.logT, T.ravel())

        def source(extra):
            return irradiance.sources(w.inputs, w.options, g, a, extra, *args)

        inside = source(end.medium)
        outside = source(end.medium._replace(interface_by_stream=None))
        absorbed = (inside.area*(inside.own-outside.own)).sum(1)
        self.assertGreater(absorbed.sum(), 0.)
        assert_allclose(inside.wind+absorbed, outside.wind, rtol=1.e-12)
        assert_allclose(inside.lost, outside.lost, rtol=1.e-12)


class PromptSpectra(unittest.TestCase):
    def test_thermalizing_captured_eddies_changes_time_and_hardness(self):
        net = hydrogen([13.6, 55., 500.])
        net.impact[:, 0], net.alpha[:] = 1.e-8, 0.
        net.power[:] = 1.e-22
        hard = (net.logT-net.logT[0])/np.ptp(net.logT)
        net.bands[:, 1] = 1.e-22*np.stack((1.-hard, hard), axis=1)/net.photon
        theta = 2.e4*K_B*net.nuclei[0]
        cloud = Clouds(0., 0., 1.e28, theta, law=CloudTail())
        model = Medium(clouds=cloud, turbulence=Cascade(), interface_light="path")
        x = np.array([[0., 1., 0.]])
        s = SimpleNamespace(passive_hot=x, passive_cold=x, pressure=1.e-9,
                            temperature=theta, rho=1.e-9/(81.*theta), temperature_ratio=81.,
                            sigma=np.sqrt(200.*theta), slip=0., inv_cool=1.,
                            present=np.array([True]), active=np.array([True]))
        w = Wind([0., 1.e18, 2.e18], 1.e18, net, medium=model)
        for eta, volume in ((0., None), (.5, None), (1., None), (1., Displacement(1.e24))):
            hot = replace(model, capture_eddy_heat=eta, displacement=volume)
            opt = replace(w.options, medium=hot)
            # A tenth of the mixture mass carries 100 theta of eddy energy.
            top = 9.+eta*(5./3. if volume else 1.)*10./capture.CP
            t = capture.CP*(top**2-1.)*theta**2/(2.*s.pressure*net.nuclei[0]**2*1.e-22)
            assert_allclose(capture.fields(w.inputs, opt, s)["inv_capture"]*t, 1., rtol=1.e-4)
            counts, missing = capture.spectrum(w.inputs, opt, s, 7.)
            mean_logT = 4.+(top*np.log(top)/(top-1.)-1.)/np.log(10.)
            h = (mean_logT-net.logT[0])/np.ptp(net.logT)
            assert_allclose(counts[0]*net.photon, 7.*np.array([1.-h, h]), rtol=1.e-5)
            assert_allclose(missing, 0., atol=1.e-13)
        for changes in (dict(turbulence=None), dict(capture_eddy_heat=1.1),
                        dict(clouds=replace(cloud, law=MixingParcel(partial_cooling=True)))):
            with self.assertRaisesRegex(ValueError, "capture_eddy_heat"):
                replace(model, **(dict(capture_eddy_heat=1.) | changes))

    def test_escaping_light_weights_earlier_hotter_stages(self):
        # Power proportional to E and unit escape hazard give S(E) = E/E_i.
        # A hard band whose fraction is proportional to E has a known yield.
        hi, lo = .92, .17
        errors = []
        for n in (50, 100):
            E = jnp.linspace(.1, 1., n)
            full, part = capture.spectral_weights(E, E, hi, lo, 1., True)
            assert_allclose([full.sum(), part.sum()], 1., rtol=1.e-13)
            assert_allclose(full @ E, (hi+lo)/2., rtol=1.e-13)
            errors.append(abs(part @ E - (2.*hi+lo)/3.))
        self.assertLess(errors[1], 1.e-8)
        self.assertLess(errors[1], .1*errors[0])

    def test_rapid_escape_inside_one_interval(self):
        E = jnp.array([0., 1.])
        k = 1000.
        # At constant power, integrate E * (S(E)-S(0)) analytically.
        p, q = 1./(1.+k), np.log1p(k)/k
        for fixed, exact in [(True, 1.-1./k), (False, (q-(1.-q)/k-p/2.)/(q-p))]:
            _, part = capture.spectral_weights(E, jnp.ones(2), 1., 0., k, fixed)
            assert_allclose(part @ E, exact, rtol=1.e-13)

    def test_stall_and_inaccessible_start(self):
        E = jnp.array([1., 2., 3.])
        rate = jnp.array([1., 0., 1.])
        # A parcel approaching E=2 can lose only half the full excess.
        full, part = capture.spectral_weights(E, rate, 3., 1., 1.)
        assert_allclose(full, [0., 0., .5])
        assert_allclose(part, [0., 0., 1.])
        full, part = capture.spectral_weights(E, rate, 4., 1., 1.)
        assert_allclose([full, part], 0.)

    def test_depleted_carbon_and_sub_band_power(self):
        net = plasma()
        # Hold H ionized and C neutral. At full abundance they cool
        # equally. Half the C light lies outside the transported bands.
        net.impact[:, 0] = 1.e-8
        net.power[:, 1] = 1.e-22
        net.power[:, 2] = 1.e-22*net.nuclei[0]/net.nuclei[1]
        net.bands[:, 1, 0] = net.power[:, 1]/net.photon[0]
        net.bands[:, 2, 1] = .5*net.power[:, 2]/net.photon[1]
        x = (net.electrons == 0.).astype(float)
        x[:2] = 0., 1.
        cold = x.copy()
        cold[2] = 0.
        theta = 1.e4*K_B*(cold @ (net.weight+net.electrons))
        model = Medium(clouds=Clouds(0., 0., 1.e28, theta, law=CloudTail()), interface_light="path")
        table = capture.table(net, spectrum=True)
        p = SimpleNamespace(plasma=net, medium=SimpleNamespace(capture=table, grains=True), curve=None)
        s = SimpleNamespace(passive_hot=np.r_[x, 0.][None], passive_cold=np.r_[cold, 0.][None],
                            pressure=1.e-9, rho=1.e-9/(81*theta), temperature=theta,
                            temperature_ratio=jnp.array([81.]), slip=0., inv_cool=1.,
                            present=np.array([True]), active=np.array([True]))
        photons, missing = capture.spectrum(p, SimpleNamespace(medium=model, mode="nei"), s)
        # One part hot to nine cold restores 10% of the gas-phase C.
        assert_allclose(photons[0]*net.photon, np.array([1., .05, 0., 0.])/1.1)
        assert_allclose(missing, 0., atol=1.e-14)

    def test_two_streams_and_retained_skin_heat(self):
        net = hydrogen([13.6, 55., 500.])
        net.bands[:] = net.power[..., None]*np.array([.3, .1])/net.photon
        sizes = Sizes((1.e28, 1.e30), (.5, .5))
        clouds = Clouds(0., 0., sizes, 8.e11, law=MixingParcel(partial_cooling=True))
        model = Medium(clouds=clouds, layers=2, exchange_depth=.25, skin_heat=.7,
                       slip_heat=1., implicit=True, interface_light="path")
        w = Wind([0., 1.e18, 2.e18], 1.e18, net, medium=model)
        s = w.initial(1., 1.e6, 1.e7, ions=[0., 1.], clouds=CloudSeed(1.e-25, temperature=1.e4))
        dt = 1.e7
        step = jax.jit(interface.exchange, static_argnames="opt")
        _, _, m, loss, _, heat = step(w.inputs, w.options, w.grid(s), s.U, s.ions, s.medium, 0., dt)
        self.assertGreater(heat.sum(), 0.)
        self.assertGreater(w.transfers(s._replace(medium=m))["partial_loss"], 0.)
        assert_allclose(dt*m.interface.sum(0)*net.photon/loss, [.3, .1], rtol=1.e-12)

    def test_emission_follows_rebinned_material(self):
        net = hydrogen([13.6, 54.4, 500.])
        sizes = Sizes((1.e28, 2.e28), (1., 0.)).resolve_velocity([0.])
        clouds = Clouds(0., 0., sizes, 8.e11, law=CloudTail(), population="sectional")
        w = Wind([0., 1.e18, 2.e18], 1.e18, net,
                 medium=Medium(clouds=clouds, slip_heat=1., interface_light="path"))
        step = jax.jit(interface.exchange, static_argnames="opt")
        counts = []
        for row in (0, 1):
            # Positive speed belongs to row 1. Both seeds must emit there.
            rho = np.zeros((4, 1))
            rho[row] = 1.e-25
            seed = CloudSeed(rho, velocity=1.e7, temperature=2.e4)
            s = w.initial(1., 1.e6, 5.e7, ions=[0., 1.], clouds=seed)
            _, _, m, *_ = step(w.inputs, w.options, w.grid(s), s.U, s.ions, s.medium, 0., 1.e7)
            self.assertGreater(m.cold[1, 0, 0], 0.)
            counts.append(m.interface)
        self.assertTrue(np.all(counts[1] > 0.))
        assert_allclose(*counts, rtol=1.e-13)

    def test_coupled_emission_and_absorption_converge(self):
        net = hydrogen([13.6, 54.4, 500.])
        law = CloudTail(cooling_fraction=.98)
        clouds = Clouds(0., 0., 1.e28, 8.e11, law=law)
        model = Medium(clouds=clouds, slip_heat=1., interface_light="path")
        w = Wind([0., 1.e18, 2.e18], 1.e18, net, medium=model)
        start = w.initial(1., 1.e6, 5.e7, ions=[0., 1.], clouds=CloudSeed(1.e-25, temperature=1.e4))
        counts = []
        for n in (1, 2, 4):
            s, prompt, dt = start, 0., 2.e8/n
            for i in range(n):
                s = w.advance(s, (i+1)*dt)
                prompt += dt*s.medium.interface.sum(0)
            self.assertEqual(s.steps, n)
            counts.append(np.r_[prompt, s.photons[2]])
        self.assertTrue(np.all(counts[-1] > 0.))
        coarse, fine = np.diff(counts, axis=0)
        self.assertTrue(np.all(abs(fine) < .6*abs(coarse)))
        residual = w.residuals(s)
        assert_allclose(residual["energy"]/s.initial[2], 0., atol=1.e-12)
        assert_allclose(residual["photons"]/s.photons[1], 0., atol=1.e-12)

    def test_requires_a_path_and_per_ion_emission(self):
        clouds = Clouds(0., 0., 1.e28, 8.e11)
        for law in ("fb22", MixingParcel()):
            with self.assertRaisesRegex(ValueError, "cooling path"):
                Medium(clouds=replace(clouds, law=law), interface_light="path")
        streams = replace(clouds, mass=Sizes((1.e28, 1.e27), (1., 0.)))
        with self.assertRaisesRegex(ValueError, "cooling path"):
            Medium(clouds=streams, stripped=StrippedGas(capture=.5), interface_light="path")
        with self.assertRaisesRegex(ValueError, "per-ion"):
            capture.table(hydrogen(), curve=([4., 5.], [1., 2.]), spectrum=True)
