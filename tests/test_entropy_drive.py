"""Eddies, thermal radiation and pressure work at cloud surfaces."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind import cloud_internal, cloud_ratios, layer_entropy, radhydro as rh
from rincewind.cascade import Cascade
from rincewind.cloud_laws import CloudTail
from rincewind.clouds import Clouds, Sizes
from rincewind.radhydro import entropy_drive


def example(shock=False):
    law = CloudTail(thin_front=1., postshock=shock, shock_pressure=shock)
    clouds = Clouds(0., 0., Sizes([1.e28, 1.e29], [.4, .6]), 8.e11,
                    f_cool=1., f_mix=1., law=law)
    cfg = rh.Medium(clouds=clouds, slip_heat=1., implicit=True, interface_light="path",
                    skin_heat=.03, layer_support=1., shear_drive=rh.EntropyDrive(),
                    internal=rh.CloudTurbulence(1.e6, drag=0.), turbulence=Cascade(.1, 1.e17))
    if shock:
        cfg = replace(cfg, skin_heat=0., displacement=rh.Displacement(1.e24))
    net = rh.hydrogen([13.6, 54.4, 500.])
    w = rh.Wind([0., 1.e18, 2.e18], 1.e18, net, medium=cfg)
    start = w.initial(1., 1.e6, 5.e7, ions=[0., 1.], eddies=(3.e6, 1.e17),
                      clouds=rh.CloudSeed(1.e-25, temperature=1.5e4))
    return w, start


class EntropyDriveTest(unittest.TestCase):
    def test_uniform_random_enthalpy_survives_bulk_and_skin_flow(self):
        weights = (.7, .25, .05)
        mass = np.ones(5)
        growth = np.array([0., .4, .25, .1, .002])
        loss = np.array([.1, .25, .4, .1, 0.])
        old = 1.5*mass[:, None]*weights
        flow = 2.5*growth[:, None]*weights
        for skin in (None, weights):
            K = cloud_internal.retained(old, mass, growth, loss, skin)
            H = cloud_internal.carried(flow, mass, growth, loss, skin)
            assert_allclose(K+.6*H, 1.5*(mass+growth-loss)[:, None]*weights)

    def test_ion_binding_and_velocity_limits(self):
        theta = np.geomspace(1., 200., 301)
        h = 2.5*theta + 14./(1.+(2./theta)**9)
        params = dict(cold=h[2], hot=h[220], pressure=.7)
        low, high = .2, 25.
        exact = layer_entropy.table(h, theta, lambda x, r: r**2, **params,
                                    cold_variance=low, hot_variance=high)
        fit = entropy_drive.table(h, theta, **params, cloud=low, wind=high)
        self.assertTrue(fit.ok)
        assert_allclose(fit.share, exact.share, rtol=1.e-4)
        assert_allclose(fit.density[2:221], exact.density[:219], rtol=1.e-3)
        self.assertLessEqual(float(fit.support), (exact.variance*exact.density/.7).min()+1.e-12)

        # Test even a profile heated well above the incident enthalpy.
        drive = rh.EntropyDrive()
        marker = .07
        for slip in [0., -30.]:
            j = entropy_drive.flux(drive, fit, h[2], slip, marker, 1.e4, 1.)
            y = np.linspace(0., 1., 401)
            q = exact.state(exact.hot*y+.5*slip**2*y*(1.-y))
            speed = float(j)/q.density
            z = marker+(1.-marker)*y
            self.assertLessEqual(np.max(speed*abs(slip)*(1.-y)/q.variance), drive.correlation+1.e-12)
            self.assertLessEqual(np.max(speed**2*(1.-z)/(q.variance*z)), 1.+1.e-12)
            self.assertLessEqual(np.max(2.*speed*(1.-y)**2/np.sqrt(q.variance)), 1.+1.e-12)

        # Across the rapid ionization rise, treating binding as constant
        # would reject a regular thermal path.
        params.update(hot=h[70])
        exact = layer_entropy.table(h, theta, lambda x, r: r**2, **params,
                                    cold_variance=.5, hot_variance=10.)
        fit = entropy_drive.table(h, theta, **params, cloud=.5, wind=10.)
        self.assertTrue(fit.ok)
        assert_allclose(fit.share, exact.share, rtol=2.e-4)
        assert_allclose(fit.density[2:71], exact.density[:69], rtol=5.e-4)

    def test_wind_budgets_and_profiles(self):
        w, start = example()
        s, rates = rh.cloud_rates(w, start)
        p = rh.driven_layer(w, start, 0)
        b, c = p.layer, p.checks
        self.assertLess(abs(c["share_error"]), 1.e-5)
        self.assertLess(c["correlation"], .15)
        self.assertLess(c["ram"], .03)
        self.assertLessEqual(c["width_over_radius"], c["depth_bound"])
        self.assertGreater(c["face_rms"], 0.)
        self.assertGreater(c["imported"], 0.)
        self.assertEqual(c["power_deficit"], 0.)
        P = float(s.pressure[0]+s.rho[0]*entropy_drive.wind_variance(w.options.medium, s)[0, 0])
        thermal = 1.5*P*float(rates.grow[0, 0])*b.volume.sum()
        self.assertGreater(c["stored_energy"], thermal)
        self.assertGreater(c["cloud_energy_fraction"], 0.)
        lost = (1.-c["share"])*.5*float(s.slip[0, 0])**2 + .97*c["share"]*b.available
        assert_allclose(p.dy @ p.dissipation, lost, rtol=1.e-6)
        for key, limit in rh.driven_limits(w, start, 0).items():
            self.assertLessEqual(limit, c[key]*(1.+1.e-6))
        first, = rh.forming_layer(w, start, 0, [1.e10], fraction=.1, cells=32)
        self.assertLess(first.checks["budget"], 1.e-9)
        self.assertLess(first.totals["captured"], first.checks["delivery_limit"])

        end = w.advance(start, 1.e8)
        self.assertGreater(w.transfers(end)["internal_capture"], 0.)
        self.assertGreater(w.transfers(end)["skin_heat"], 0.)
        assert_allclose(w.residuals(end)["energy"]/end.initial[2], 0., atol=1.e-10)
        with TemporaryDirectory() as folder:
            file = Path(folder)/"surface.npz"
            w.save(end, file)
            np.testing.assert_array_equal(w.advance(w.resume(file), 2.e8).U, w.advance(end, 2.e8).U)

    def test_supported_shock_in_occupied_volume(self):
        w, start = example(shock=True)
        s, _ = rh.cloud_rates(w, start)
        cfg = w.options.medium
        f, b, pressure = blend = cloud_ratios.blends(s, cfg.clouds)
        P, sc, sh = entropy_drive.edges(cfg, s, blend)
        self.assertTrue(np.all(b < 1.))
        self.assertTrue(np.all(sc > 0.))
        assert_allclose(sh, s.sigma**2/3.)
        assert_allclose(P + (s.rho*b)*s.slip**2, s.pressure+s.rho*(sh+s.slip**2))
        assert_allclose(2.5*b*pressure/s.rho+.5*(b*s.slip)**2,
                        2.5*s.pressure/s.rho+.5*s.slip**2)

        end = w.advance(start, 1.e8)
        transfer = w.transfers(end)
        self.assertEqual(transfer["skin_heat"], 0.)
        self.assertGreater(transfer["internal_capture"], 0.)
        assert_allclose(w.residuals(end)["energy"]/end.initial[2], 0., atol=1.e-10)
        assert_allclose(w.residuals(end)["internal_energy"]/end.medium.cloud_K.sum(),
                        0., atol=1.e-10)

    def test_shocked_layer_is_limited_by_uncompressed_cloud(self):
        w, _ = example(shock=True)
        gas = w.options.medium
        clouds = Clouds(0., 0., 1.e30, 8.e11, f_cool=1., f_mix=1., law=gas.clouds.law)
        cfg = replace(gas, clouds=clouds, cloud_ions=(1., 0.))
        w = rh.Wind([0., 1.e18, 2.e18], 1.e18, rh.hydrogen([13.6, 54.4, 500.]), medium=cfg)
        start = w.initial(10., 2.e4, np.array([4.e7, 1.e8]), ions=[0., 1.],
                          eddies=(9.e6, 1.e17), clouds=rh.CloudSeed(1.e-28, temperature=1.e4))
        s, _ = rh.cloud_rates(w, start)
        f = cloud_ratios.blends(s, clouds).hot
        speed = s.rho*s.capture_limit/(s.cold_pressure/s.temperature)
        assert_allclose(speed*np.sqrt((4.+f)*(1.-f))/f, np.sqrt(s.face_variance))

    def test_cooling_can_stir_cloud_when_slip_is_small(self):
        w, _ = example(shock=True)
        gas = replace(w.options.medium, skin_heat=.2)
        start = w.initial(10., 3.e4, 5.e3, ions=[0., 1.], eddies=(1.e6, 1.e17),
                          clouds=rh.CloudSeed(1.e-28, temperature=1.5e4))
        s, _ = rh.cloud_rates(w, start)
        blend = cloud_ratios.blends(s, gas.clouds)
        _, sc, sh = entropy_drive.edges(gas, s, blend)
        assert_allclose(sc, sh + np.zeros_like(sc))
        # Per gram crossing the surface, the random enthalpy coming
        # in equals the amount leaving. Gas pressure also does work.
        energy = 1.e12
        book = SimpleNamespace(grow=1., eddy_loss=2.5*sh, radiation=energy+2.5*sh, partial=0.)
        stir, heat, carried = entropy_drive.retain(gas, s, book)
        assert_allclose(carried.sum(-1), 2.5*sc)
        assert_allclose(stir+heat, .2*energy)
        assert_allclose(stir, s.layer_drive*.2*energy)
        self.assertTrue(np.all(stir > .5*s.slip**2))

    def test_windward_areas_and_energy(self):
        first, _ = example(shock=True)
        gas = first.options.medium
        law = replace(gas.clouds.law, annuli=3, bow_shock=True)
        cfg = replace(gas, clouds=replace(gas.clouds, law=law), skin_heat=.03)
        w = rh.Wind([0., 1.e18, 2.e18], 1.e18, rh.hydrogen([13.6, 54.4, 500.]), medium=cfg)
        start = w.initial(1., 1.e6, np.array([5.e7, 1.e6]), ions=[0., 1.],
                          eddies=(3.e6, 1.e17), clouds=rh.CloudSeed(1.e-25, temperature=1.5e4))
        s, rates = rh.cloud_rates(w, start)
        mu, head = cloud_ratios.windward(s, law)
        beta = 5./3.*(s.pressure/s.rho+s.shock_variance)/s.slip**2
        projected = np.maximum(1.-beta, 0.)
        assert_allclose(4.*(head*mu).sum(0), projected)
        assert_allclose(head.sum(0), 1.)
        tail = s._replace(shape=50.*s.shape)
        area, _ = cloud_ratios.weights(tail, law)
        assert_allclose(area.sum(0), 1.)
        assert_allclose(area[1:]*law.exposed(tail), head[1:]*s.retained**(2./3.))
        f = law.shares(s)
        assert_allclose(f.sum(0), 1.)
        assert_allclose(f[1:, :, 1], 0.)
        supply = s.N*np.pi*(s.radius*s.retained**(1./3.))**2*s.rho*np.abs(s.slip)
        self.assertTrue(np.all(rates.grow*f[1:].sum(0) <= supply*projected))
        # Pressure after the oblique shock includes the assigned
        # wind stress. Angle integration recovers the disk flux.
        blend = cloud_ratios.blends(s, cfg.clouds)
        pressure, _, _ = entropy_drive.edges(cfg, s, blend)
        upstream = s.pressure+s.rho*s.shock_variance
        assert_allclose(pressure/upstream, (5.*np.maximum(1., mu**2/beta)-1.)/4.)

        coarse = rh.windward_bounds(w, start, intervals=16)
        limit = rh.windward_bounds(w, start)
        assert_allclose(limit["uptake"], rates.grow)
        for name in ("power", "uptake"):
            self.assertTrue(np.all(limit[name] <= (1.+1.e-10)*limit["maximum_"+name]))
            self.assertTrue(np.all(limit["maximum_"+name] <= coarse["maximum_"+name]))
            assert_allclose(limit[name][:, 1], limit["ambient_"+name][:, 1])
            assert_allclose(limit[name][:, 1], limit["maximum_"+name][:, 1])

        # A stream keeps only part of the eddies it just received if
        # some of the captured material escapes in the same step.
        book = SimpleNamespace(grow=1., radiation=np.full(f.shape[1:], 1.e14),
                               eddy_loss=1.e13, partial=0.)
        work, heat, eddies = entropy_drive.retain(cfg, s, book)
        book.carried = .42*eddies
        book.radiation = book.radiation - book.carried.sum(-1)
        light = entropy_drive.light(cfg, s, book)
        self.assertTrue(np.all(light >= 0.))
        assert_allclose(light.sum((0, 1)), book.radiation)
        assert_allclose(light[:, 1].sum(0), work+heat)

        with self.assertRaisesRegex(ValueError, "positive uptake"):
            rh.driven_layer(w, start, 1, path=2)
        for path in [0, 2]:
            layer = rh.driven_layer(w, start, 0, path=path)
            self.assertEqual(layer.checks["power_deficit"], 0.)
            self.assertLess(abs(layer.checks["share_error"]), 1.e-5)
            bounds = rh.driven_limits(w, start, 0, path=path)
            self.assertLessEqual(bounds["diffuse_fraction"], layer.checks["diffuse_fraction"])

        end = w.advance(start, 1.e8)
        self.assertGreater(w.transfers(end)["skin_heat"], 0.)
        self.assertGreater(float(end.medium.interface.sum()), 0.)
        assert_allclose(w.residuals(end)["energy"]/end.initial[2], 0., atol=1.e-10)
        assert_allclose(w.residuals(end)["internal_energy"]/end.medium.cloud_K.sum(),
                        0., atol=1.e-10)
