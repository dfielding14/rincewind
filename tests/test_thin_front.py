"""A conducting front can cross a cooling gap without radiating there."""

from dataclasses import replace
from types import SimpleNamespace
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose

from rincewind import clouds, cooling_front, radhydro as rh
from rincewind.cascade import Cascade
from rincewind.cloud_laws import CloudTail
from rincewind.physics import Cooling
from rincewind.radhydro import capture


class ThinFront(unittest.TestCase):
    def test_across_breaks_and_beyond_last_knot(self):
        # Integrand in d ln T is proportional to 1/T, 1 and T in turn.
        law = Cooling([1., 2., 3., 4.], [1., 1., 1.5, 8./3.])
        integral = 2.5*11.*5.*(.5 + .5*np.log(1.5) + 2./6.)
        actual = cooling_front.rate(np.array([1., .5, 6.]), 5., -2., 11., law)
        assert_allclose(actual, [2.*integral/12.**2, 0., 0.])

    def test_constant_loss_with_clipped_edges(self):
        h = np.arange(1., 6.)
        r, w = jax.jit(cooling_front.tabulated)(h, 2., 7., 1.1, 3.8, 1.)
        assert_allclose(r, 7.*2.7/3.2**2)
        assert_allclose(w.sum(), 1.)
        assert_allclose(w @ h, 1.1+2.7/3.)
        self.assertEqual(w[-1], 0.)

    def test_no_light_from_a_gap(self):
        h, power = np.arange(1., 5.), np.array([2., 0., 0., 6.])
        r, w = cooling_front.tabulated(h, 1., power, 1., 4., 0.)
        assert_allclose(r, 8./9.)
        assert_allclose(w, [.5, 0., 0., .5])
        time, _ = capture.path(h, power, 4., 1.)
        self.assertTrue(np.isinf(time))
        for hot in (0., 5.):
            r, w = cooling_front.tabulated(h, 1., power, 1., hot, 0.)
            self.assertEqual(r, 0.)
            assert_allclose(w, 0.)

    def test_some_heat_passes_through_the_front(self):
        h = np.arange(1., 6.)
        for b in (.03, .4, 1.-1.e-10):
            rate, w = cooling_front.tabulated(h, 2., 7., 1.1, 3.8, 1., to_cloud=b)
            assert_allclose(rate*(1.-b)*(1.+b), 7.*2.7/3.2**2)
            assert_allclose(w.sum(), 1.)
            assert_allclose(w @ h, 1.1 + 2.7*(1.+2.*b)/(3.*(1.+b)))

    def test_common_stress_requires_both_donors(self):
        model = SimpleNamespace(layer_support=1., shear_drive=None)
        s = SimpleNamespace(pressure=4., rho=1., slip=0., confining=6.,
                            cold_pressure=2., temperature=2./3., cold_sigma=1.)
        blend = SimpleNamespace(pressure=4., speed_ratio=1.)
        thermal = np.array([s.temperature, 2., 4.])
        density = 4./capture.front_theta(model, s, blend, thermal)
        assert_allclose(density, [3., 5./3., 1.])
        s.cold_sigma = 0.
        assert_allclose(capture.front_theta(model, s, blend, thermal), thermal)
        s.cold_sigma, s.confining = 2., 4.
        assert_allclose(capture.front_theta(model, s, blend, thermal), thermal)

    def test_cooling_in_the_cloud_law(self):
        q = np.array([[1., 2., 9., 0.]])
        C = np.array([[12.*np.pi, 0., 0., 0., 1.]])
        cl = clouds.Clouds(0., 0., 1., 1., law=CloudTail(thin_front=1.))
        s = clouds.local(q, C, cl, None, retained_mass=C[:, 0])
        fast = 5.*9.*(9.-1.)/22.**2
        expected = cl.law(s._replace(inv_capture=fast), cl, None)
        assert_allclose(cl.law(s, cl, Cooling.power_law(1., 0., 1.)), expected)
        setup = {"cloud_"+k: v for k, v in cl.metadata().items()}
        self.assertEqual(clouds.Clouds.from_run(setup), cl)
        with self.assertRaises(ValueError):
            replace(cl.law, cooling_fraction=.98)
        with self.assertRaisesRegex(ValueError, "residence time"):
            replace(cl.law, supply="reserve")
        with self.assertRaises(ValueError):
            rh.Medium(clouds=cl, interface_light="path", slip_heat=1., capture_dust=True)

    def test_radiating_cloud_with_two_shock_angles(self):
        law = CloudTail(postshock=True, annuli=2, shock_pressure=True, thin_front=1.)
        cl = clouds.Clouds(0., 0., 1.e28, 8.e11, f_cool=1., f_mix=1., law=law)
        cfg = rh.Medium(clouds=cl, slip_heat=1., interface_light="path")
        net = rh.hydrogen([13.6, 54.4, 500.])
        w = rh.Wind([0., 1.e18, 2.e18], 1.e18, net, medium=cfg)
        seed = rh.CloudSeed(1.e-25, temperature=1.e4)
        state = w.initial(1., 1.e6, 5.e7, ions=[0., 1.], clouds=seed)
        s, exchange = rh.cloud_rates(w, state)
        self.assertGreater(exchange.grow.min(), 0.)
        for path in range(2):
            front, = rh.shear_layers(w, state, 0, path=path)
            assert_allclose(front.thin_time * s.inv_capture[path, 0, 0], 1.)
            bound = rh.shear_limits(w, state, 0, path=path, composition=None)
            self.assertLessEqual(bound.time, front.time*(1.+1.e-10))
            self.assertLessEqual(bound.wind_time, front.wind_time*(1.+1.e-10))
            assert_allclose(bound.thin_time, front.thin_time)
        spectrum = jax.jit(capture.spectrum, static_argnames="opt")
        photons, unassigned = spectrum(w.inputs, w.options, s)
        assert_allclose(unassigned, 0., atol=1.e-13)
        energy = photons @ net.photon
        self.assertGreater(energy.min(), 0.)
        self.assertLessEqual(energy.max(), 1.)

    def test_tabulated_losses_approach_exact_power_law(self):
        law = Cooling.power_law(.3, -2./3., 1.)
        exact = cooling_front.rate(1.04, 89., 12., 3., law, exponent=.5)
        error = []
        for n in [41, 161]:
            T = np.geomspace(1., 100., n)
            rho = 3./T
            loss = rho**2 * law.rate_at(T, np)
            inverse, light = cooling_front.tabulated(
                2.5*T, rho, loss, 2.5*1.04, 2.5*89., 12., .5)
            error.append(abs(float(inverse/exact)-1.))
            assert_allclose(light.sum(), 1.)
        self.assertLess(error[-1], .002)
        self.assertLess(error[-1], error[0]/10.)

    def test_heat_reaches_an_unlayered_cloud(self):
        cl = clouds.Clouds(0., 0., 1.e28, 8.e11, law=CloudTail(thin_front=.75))
        cfg = rh.Medium(clouds=cl, slip_heat=1., implicit=True, interface_light="path",
                        skin_heat=.03, layer_support=1., internal=rh.CloudTurbulence(1.e6),
                        turbulence=Cascade(.1, 1.e17))
        net = rh.hydrogen([13.6, 54.4, 500.])
        w = rh.Wind([0., 1.e18, 2.e18], 1.e18, net, medium=cfg)
        start = w.initial(1., 1.e6, 1.e7, ions=[0., 1.], clouds=rh.CloudSeed(1.e-25))
        end = w.advance(start, 1.e9)
        self.assertGreater(w.transfers(end)["skin_heat"], 0.)
        assert_allclose(w.residuals(end)["energy"]/end.initial[2], 0., atol=1.e-12)
        s, _ = rh.cloud_rates(w, end)
        layer, = rh.shear_layers(w, end, 0, composition=None, refine=1, stability=True)
        self.assertIn(layer.stability.fixed, (0, 1))
        bound = rh.shear_limits(w, end, 0, composition=None)
        assert_allclose(layer.thin_time * s.inv_capture[0, 0], 1.)
        assert_allclose(bound.thin_time, layer.thin_time)
        self.assertEqual(layer.to_cloud, .03)
        self.assertLessEqual(bound.cloud_time, layer.cloud_time)
        for options in (dict(skin_heat=1.), dict(internal=None), dict(layer_support=-.2)):
            with self.assertRaises(ValueError):
                replace(cfg, **options)
