"""Momentum and energy shared by a wind, a mixing layer and a cloud."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind import radhydro as rh
from rincewind.cascade import Cascade
from rincewind.cloud_laws import CloudTail
from rincewind.clouds import Clouds


def model():
    cl = Clouds(0., 0., 1.e28, 8.e11, f_cool=1., f_mix=1., law=CloudTail(thin_front=1.))
    return rh.Medium(clouds=cl, slip_heat=1., implicit=True, interface_light="path",
                     skin_heat=.03, layer_support=1., shear_drive=rh.ShearDrive(),
                     internal=rh.CloudTurbulence(1.e6, drag=0.), turbulence=Cascade(.1, 1.e17))


class ShearDriveTest(unittest.TestCase):
    def test_cloud_receives_heat_and_random_motion(self):
        cfg = model()
        net = rh.hydrogen([13.6, 54.4, 500.])
        w = rh.Wind([0., 1.e18, 2.e18], 1.e18, net, medium=cfg)
        start = w.initial(1., 1.e6, 2.e7, ions=[0., 1.], clouds=rh.CloudSeed(1.e-25),
                          eddies=(3.e6, 1.e17))
        s, rate = rh.cloud_rates(w, start)
        self.assertGreater(rate.grow.min(), 0.)
        self.assertGreater(s.layer_drive.min(), 0.)
        limit = s.rho*s.capture_limit*w.phases(start)["interface_area"]
        self.assertTrue(np.all(rate.grow <= limit*(1.+1.e-12)))
        end = w.advance(start, 1.e8)
        transfer = w.transfers(end)
        drive = transfer["internal_capture"]
        heat = transfer["skin_heat"]
        self.assertGreater(heat, 0.)
        self.assertGreater(drive, 0.)
        self.assertLessEqual(drive/(heat+drive), cfg.shear_drive.strength)
        assert_allclose(w.residuals(end)["energy"]/end.initial[2], 0., atol=1.e-10)
        assert_allclose(w.residuals(end)["internal_energy"]/end.medium.cloud_K.sum(),
                        0., atol=1.e-10)
        with TemporaryDirectory() as d:
            path = Path(d) / "interface.npz"
            w.save(end, path)
            restart = w.advance(w.resume(path), 2.e8)
            direct = w.advance(end, 2.e8)
            np.testing.assert_array_equal(restart.U, direct.U)
            np.testing.assert_array_equal(restart.medium.cloud_K, direct.medium.cloud_K)

        profile = rh.driven_layer(w, start, 0)
        assert_allclose(profile.layer.light.sum(), 1.-cfg.skin_heat, atol=1.e-4)
        self.assertGreater(profile.layer.temperature.min(), 0.)
        self.assertLess(np.max(profile.covariance/profile.variance),
                        1.01*cfg.shear_drive.correlation)
        # Without the cold-edge barrier the thin time was too short by
        # a factor of 3.28. The corrected layer fits its parent.
        assert_allclose(profile.checks["time_ratio"], 1., rtol=.02)
        self.assertLess(profile.checks["cloud_fraction"], 1.)
        self.assertLess(profile.checks["width_over_radius"], .51)

        start = w.initial(1., 1.e6, 5.e7, ions=[0., 1.], eddies=(3.e6, 1.e17),
                          clouds=rh.CloudSeed(1.e-25, temperature=1.5e4))
        good = rh.driven_layer(w, start, 0).checks
        assert_allclose(good["time_ratio"], 1., rtol=.02)
        self.assertLess(good["cloud_fraction"], .2)
        self.assertLess(good["width_over_radius"], .51)

    def test_flux_fits_the_available_motions(self):
        # Sample entire layers with and without stored ionization energy.
        p, cold, variance = 2., 5., .06
        drive = rh.ShearDrive()
        y = np.linspace(0., 1., 257)
        for hot, slip, marker in [(40., 7., .2), (9.e3, -200., .001),
                                  (8., 0., .98), (6., .1, 1.)]:
            g = float(drive.fraction(cold, hot, slip, variance))
            j = float(drive.flux(p, variance, cold, hot, slip, marker, 1.e4, 1.))
            self.assertGreater(j, 0.)
            excess = (hot-cold+.5*slip**2*(1.-y))*y
            q = g*(1.-y)*excess
            rms = np.sqrt(variance+q/2.5)
            wind = marker+(1.-marker)*y

            for stored in (0., .9):
                theta = (1.-stored)*(cold+excess-q)/2.5
                vn = (j/p)*(theta+rms**2)
                self.assertLessEqual(np.max(vn*abs(slip)*(1.-y)/rms**2),
                                     drive.correlation+1.e-12)
                self.assertLessEqual(np.max((vn/rms)**2*(1.-wind)/wind), 1.+1.e-12)
                self.assertLessEqual(np.max(2.*vn/rms*(1.-y)**2), 1.+1.e-12)
                self.assertLessEqual((2./marker-1.)*vn[0],
                                     np.hypot(vn[0], rms[0])*(1.+1.e-12))
                two_way = (4.+marker)*(1.-marker)*(vn[0]/marker)**2
                self.assertLessEqual(two_way, variance*(1.+1.e-12))
        self.assertEqual(drive.flux(p, 0., cold, 40., 7., .2, 1., 1.), 0.)
        self.assertEqual(drive.flux(p, variance, cold, 40., 7., .2, 1., 0.), 0.)

    def test_invalid_physics_combinations(self):
        for bad in (dict(strength=1.), dict(correlation=0.), dict(width=np.inf)):
            with self.assertRaises(ValueError):
                rh.ShearDrive(**bad)
        cfg = model()
        with self.assertRaisesRegex(ValueError, "layer_support"):
            replace(cfg, layer_support=0.)
        with self.assertRaisesRegex(ValueError, "single CloudTail"):
            replace(cfg, clouds=replace(cfg.clouds, law=CloudTail(thin_front=1.5)))
        with self.assertRaisesRegex(ValueError, "heating"):
            replace(cfg, internal=replace(cfg.internal, capture=.2))

    def test_steady_layer_rechecks_density_dependent_lines(self):
        from rincewind.radhydro import line_cooling

        # Loss coefficient n/(1+n²), above a fixed continuum.
        coeff = np.zeros((10, 1, 2))
        coeff[[2, 7]] = 1.
        lines = line_cooling.Lines(1., np.array([0]), coeff)
        h = np.array([1., 4., 6.])
        rho = 2./h
        electron = np.ones_like(h)
        for abundance in (None, np.array([.3])):
            def loss(f):
                line = line_cooling.emission(lines, f, 1./rho, electron, abundance)
                return (f*rho)**2 * (.3+np.asarray(line))

            cool = line_cooling.variable_density(lines, h, rho, loss(1.), electron, abundance)
            points = np.linspace(1., 6., 11)
            for f in (1., .24, .004):
                assert_allclose(cool(points, f*np.interp(points, h, rho)),
                                np.interp(points, h, loss(f)), rtol=1.e-13)

    def test_a_gap_in_cooling_can_stop_an_insulated_front(self):
        from rincewind import cooling_front

        h = np.arange(1., 5.)
        loss = np.array([0., 0., 1., 2.])
        for beta in (0., .01):
            inv, _ = cooling_front.tabulated(h, 1., loss, 1., 4., 1., to_cloud=beta)
            self.assertGreater(inv, 0.)
            inv, _ = cooling_front.tabulated(h, 1., loss, 1., 4., 1.,
                                              to_cloud=beta, drive=.02)
            self.assertEqual(inv, 0.)
