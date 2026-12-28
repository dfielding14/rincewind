"""Analytic profiles, residence times and distinct paths across a cooling dip."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.shear import layers, limits


class ShearLayers(unittest.TestCase):
    def test_heat_into_cloud(self):
        # Constant loss with both rising and turning profiles.
        for k in (0., .35, .92):
            for b in (.001, .17, .77):
                gap = 1.-k
                front, = layers([0., 1.], 1., 1., cold=0., hot=gap,
                                 slip=np.sqrt(2.*k), to_cloud=b)
                y = front.fraction
                assert_allclose(front.enthalpy, b*y+(gap-b)*y*y)
                assert_allclose(front.time, 2.*(1.-b))
                assert_allclose(front.light.sum()+front.to_cloud, 1.)
                assert_allclose(front.wind_ratio, 1.)
                assert_allclose(front.thin_time, (1.-b*b)/(2.*gap))

    def test_cloud_in_thermal_balance(self):
        # Loss vanishes at the cold edge. A nonzero flux can still
        # depart from it, with e'' = w² e in this example.
        for w in (2., 8.):
            b = w / np.sinh(w)
            front, = layers([0., 1.], 1., [0., w*w], cold=0., hot=1.,
                             slip=0., to_cloud=b)
            assert_allclose(front.enthalpy, np.sinh(w*front.fraction)/np.sinh(w))
            assert_allclose(front.time, 1.)
            assert_allclose(front.light.sum(), 1.-b)
        for b in (-.1, 1., np.nan):
            with self.assertRaisesRegex(ValueError, "to_cloud"):
                layers([0., 1.], 1., 1., cold=0., hot=1., slip=0., to_cloud=b)
            with self.assertRaisesRegex(ValueError, "to_cloud"):
                limits([0., 1.], 1., 1., cold=0., hot=1., slip=0., to_cloud=b)

    def test_minimum_heat_to_cross_a_gap(self):
        data = ([0., .1, .8], 1., [0., 0., 5.])
        cfg = dict(cold=0., hot=.8, slip=np.sqrt(.4))
        with self.assertRaisesRegex(ValueError, "gap"):
            layers(*data, **cfg, to_cloud=.2)
        front, = layers(*data, **cfg, to_cloud=.4)
        gap = front.enthalpy < .1
        y = front.fraction[gap]
        assert_allclose(front.enthalpy[gap], .4*y - .2*y*y)
        assert_allclose(front.light[gap], 0.)
        assert_allclose(front.light.sum(), .6)

    def test_finite_heat_limits_for_constant_loss(self):
        # Energy conservation fixes the time even on a returning path.
        for k in (0., .35, .5, .92):
            for beta in (1.e-8, .17, .77, np.nextafter(1., 0.)):
                b = limits([0., 1.], 1., 1., cold=0., hot=1.-k,
                           slip=np.sqrt(2.*k), to_cloud=beta)
                tau = 2.*(1.-beta)
                assert_allclose([b.time, b.volume, b.cloud_time, b.wind_time],
                                [tau, tau/2., tau/3., tau/6.])
                assert_allclose(b.thin_time, (1.-beta)*(1.+beta)/(2.*(1.-k)))

    def test_finite_heat_limits_for_vanishing_cold_loss(self):
        # The known solution is sinh(8Y)/sinh(8), with tau=1.
        b = limits([0., 1.], 1., [0., 64.], cold=0., hot=1., slip=0.,
                   to_cloud=8./np.sinh(8.))
        self.assertTrue(.9 < b.time <= 1.)
        data = ([0., .1, .8], 1., [0., 0., 5.])
        cfg = dict(cold=0., hot=.8, slip=np.sqrt(.4))
        with self.assertRaisesRegex(ValueError, "gap"):
            limits(*data, **cfg, to_cloud=.2)
        with self.assertRaisesRegex(ValueError, "gap"):
            limits(*data, cold=0., hot=.8, slip=0., to_cloud=.1)
        b = limits(*data, **cfg, to_cloud=.4)
        front, = layers(*data, **cfg, to_cloud=.4)
        self.assertTrue(0. < b.time <= front.time)
        self.assertEqual(b.thin_time, front.thin_time)

    def test_finite_heat_limits_on_returning_path(self):
        # All cooling occurs close to the cloud. The wind-edge moment
        # then forces the time close to the thin estimate despite k>.5.
        h = [0., .002, .003, .12, .25, .3, .35]
        density = np.array([4., 7., 2., 5., 1., 9., 3.])
        for p in (.5, 1., 1.5):
            loss = [1., 1., 0., 0., 0., 0., 0.] * density**(p-1.)
            opts = dict(cold=0., hot=.25, slip=np.sqrt(1.5), exponent=p, to_cloud=.01)
            b = limits(h, density, loss, **opts)
            front, = layers(h, density, loss, **opts)
            self.assertGreater(front.maximum, .25)
            self.assertGreater(b.time / b.thin_time, .97)
            self.assertLessEqual(b.time, front.time*(1.+1.e-10))
            self.assertLessEqual(b.volume, front.volume.sum()*(1.+1.e-10))
            self.assertLessEqual(b.cloud_time, front.cloud_time)
            self.assertLessEqual(b.wind_time, front.wind_time)

    def test_finite_heat_thin_light_shortfall(self):
        # Check the incident-power units, including subtraction of
        # the heat conducted to the cloud from both spectra.
        h = [0., .5, 1.]
        loss = [1., 1., 101.]
        beta = .2
        opts = dict(cold=0., hot=1., slip=0., to_cloud=beta)
        b = limits(h, 1., loss, **opts)
        front, = layers(h, 1., loss, **opts)
        predicted = np.sqrt(beta**2 + (1.-beta**2)/52.) - beta
        assert_allclose(b.light_error, .5 - beta - predicted)
        observed = front.light[front.enthalpy < .5].sum()
        self.assertGreaterEqual(observed - predicted, b.light_error)

    def test_first_crossing_slope_strengthens_light_limit(self):
        # E=d sinh(wY)/sinh(w) is rising. Its steep slope raises
        # the bound on flux through the middle knot from 2 sqrt(k e)
        # to e+k.
        k, d, w, e = .4, .6, 20., .12
        beta = d*w/np.sinh(w)
        h = np.array([0., e, d])
        b = limits(h, 1., 2.*k+w*w*h, cold=0., hot=d,
                   slip=np.sqrt(2.*k), to_cloud=beta)
        area = e*(4.*k+w*w*e)/(d*(4.*k+w*w*d))
        predicted = np.sqrt(beta**2+(1.-beta**2)*area)
        assert_allclose(b.light_error, e+k-predicted)

    def test_cloud_tangent_requires_mass_above_the_wind_enthalpy(self):
        # The cold heat flux forces a temperature overshoot through
        # the high-density part of the table.
        data = ([0., .1, .18, .3], [1., 1., 100., 100.], 1.)
        opts = dict(cold=0., hot=.1, slip=np.sqrt(1.8), to_cloud=.9)
        b = limits(*data, **opts)
        front, = layers(*data, **opts)
        self.assertTrue(10.*front.time < b.cloud_time <= front.cloud_time)
        self.assertTrue(8.*front.time < b.wind_time <= front.wind_time)

    def test_constant_loss(self):
        front, = layers([1., 4.], 1., 2., cold=np.float32(1.),
                        hot=np.float32(4.), slip=np.float32(2.))
        y = front.fraction
        assert_allclose(front.enthalpy, 1. + 3.*y**2)
        assert_allclose([front.available, front.time, front.thin_time], [5., 5., 25./12.])
        assert_allclose([front.light.sum(), front.light @ y], [1., 1./3.])
        assert_allclose([front.wind_time, front.cloud_time], [5./6., 5./3.])
        assert_allclose([front.width(.2), front.speed(.2)], [.5, .2])
        b = limits([1., 4.], 1., 2., cold=1., hot=4., slip=2.)
        self.assertEqual(b, limits([1., 4.], 1., 2., cold=1., hot=4., slip=2., to_cloud=0.))
        assert_allclose([b.time, b.volume, b.cloud_time, b.wind_time],
                        [5., 2.5, 5./3., 5./6.])
        self.assertEqual(b.light_error, 0.)

    def test_budget_for_nonmonotone_density(self):
        h = [0., .24, .5, 1.]
        density = [1., 15., 2., 12.]
        for p in (.5, 1.5):
            # A cooling maximum near the wind gives the thin estimate
            # too little emission below h=.5, even with no shear.
            power = np.array([1., .2, 1., 110.]) * (np.array(density)/12.)**(p-1.)
            cfg = dict(cold=0., hot=1., slip=0., exponent=p)
            b = limits(h, density, power, **cfg)
            l, = layers(h, density, power, **cfg)
            self.assertGreater(b.light_error, .35)
            self.assertLess(b.time, l.time)
            self.assertLess(b.wind_time, l.wind_time)
            self.assertLess(b.cloud_time, l.cloud_time)
            self.assertLess(b.volume, l.volume.sum())

    def test_without_slip(self):
        # The temperature stays very close to the cloud's until Y is near 1.
        h = np.array([0., .3, 1.])
        b = 14.
        q = b*b*(h + 1./(np.cosh(b)-1.))
        front, = layers(h, 1., q, cold=0., hot=1., slip=0.)
        assert_allclose(front.time, 1.)
        x = (np.cosh(b * front.fraction) - 1.) / (np.cosh(b)-1.)
        assert_allclose(front.enthalpy, x, rtol=1.e-9, atol=2.e-10)

    def test_turn_close_to_a_cooling_minimum(self):
        # The reversal itself can approach a temperature of heat balance.
        h = [0., 1.e-5, 5.e-4, .001, .4]
        q = [100., .1, .01, 50., 50.]
        front, = layers(h, 1., q, cold=0., hot=.0003, slip=np.sqrt(1.9994))
        self.assertTrue(.0005 < front.maximum < .001)
        assert_allclose(front.volume @ np.interp(front.enthalpy, h, q), 1.)
        assert_allclose(front.light.sum(), 1.)

    def test_balance_of_heat_and_loss_at_wind_boundary(self):
        # The wind enthalpy itself is a stationary point of the rate
        # threshold. A finite part of the path lies very close to it.
        h = [0., 1/64, 1/32 - 1/4096, 1/32, .3]
        q = [4 - 1/64, 0., 0., 1., 2.]
        front, = layers(h, 1., q, cold=0., hot=1/32, slip=np.sqrt(31/16))
        assert_allclose(front.time, 31/16)
        assert_allclose(front.maximum, 1/32)
        assert_allclose(front.volume @ np.interp(front.enthalpy, h, q), 1.)

    def test_heated_above_the_wind_temperature(self):
        k = .97
        h = 1.-k
        for w in (3., np.pi, np.pi + 1.e-8, 3.6):
            a = h / (1. - np.cos(w))
            q0 = 2.*k + a*w**2
            table = [0., h, q0/w**2, .3]
            loss = [q0, q0-w*w*h, 0., 0.]
            front, = layers(table, 1., loss, cold=0., hot=h, slip=np.sqrt(2.*k))
            assert_allclose(front.enthalpy, a*(1. - np.cos(w * front.fraction)), atol=1.e-11)
            assert_allclose(front.maximum, h if w < np.pi else 2.*a)
            assert_allclose(front.time, 1.)
            # A pinned, constant-density layer has growth rate w² - pi².
            # Its sign changes when the temperature slope in the wind flips.
            slope = 1. - 2.*k + front.wind_ratio
            assert_allclose(slope, a*w*np.sin(w), atol=1.e-11)
            if w != np.pi:
                self.assertLess(slope*(w*w - np.pi**2), 0.)

    def test_cooling_minimum_gives_distinct_profiles(self):
        h = np.array([0., .0001, .00025, .001, .1, .3])
        loss = np.array([2., .1, 300., 0., 0., 0.])
        density = np.array([1.e5, 3000., 500., 100., 1., .5])
        result = layers(h, density, loss, cold=0., hot=.1, slip=np.sqrt(1.8))
        b = limits(h, density, loss, cold=0., hot=.1, slip=np.sqrt(1.8))
        for layer in result:
            self.assertLessEqual(b.time, layer.time*(1.+1.e-10))
            self.assertLessEqual(b.volume, layer.volume.sum()*(1.+1.e-10))
            self.assertLessEqual(b.wind_time, layer.wind_time)
            self.assertLessEqual(b.cloud_time, layer.cloud_time)
        self.assertEqual(len(result), 3)
        self.assertLess(result[0].maximum, result[1].maximum)
        self.assertLess(result[1].maximum, result[2].maximum)
        # Equal speeds can give very different photon and mass budgets.
        assert_allclose(result[0].time, result[1].time)
        self.assertGreater(result[0].wind_time, 2.*result[2].wind_time)
        for layer in result:
            assert_allclose(layer.volume.sum(), .5*layer.time)
            assert_allclose(layer.volume @ np.interp(layer.enthalpy, h, loss), 1.)
            assert_allclose(layer.wind_time + layer.cloud_time, layer.mass.sum())
            y = layer.fraction
            r = layer.light @ (y/(1.-y))
            assert_allclose(layer.wind_ratio, r)
            assert_allclose(layer.time/layer.thin_time, 1.-1.6*r+r*r)
            self.assertTrue(np.all(layer.enthalpy <= y-.9*y*y+1.e-9))

    def test_pressure_scaling(self):
        # Double every density. A binary collisional loss then quadruples.
        def trial(p):
            h = np.linspace(1., 4., 11)
            rho = p/h
            front, = layers(h, rho, rho**2, cold=1.14, hot=3.8, slip=1., exponent=.5)
            return front
        a, b = trial(1.), trial(2.)
        assert_allclose(b.light, a.light)
        assert_allclose(b.time, a.time*.5)
        assert_allclose(b.volume.sum(), a.volume.sum()*.25)

    def test_additional_cooling_peak_above_the_hot_boundary(self):
        h = [0., .002, .02, .0794, .08, .096, .104, .3]
        q = [20., .01, .01, .01, .2425, .2425, .01, .01]
        fronts = layers(h, 1., q, cold=0., hot=.02, slip=1.4)
        assert_allclose([f.maximum for f in fronts], [.0836447, .1014018, .2202257],
                        rtol=1.e-6)
        for f in fronts:
            assert_allclose(f.volume @ np.interp(f.enthalpy, h, q), 1.)

    def test_invalid_thermodynamics(self):
        for q, speed in (([0., 1.], 1.), ([1., -1.], 0.), ([1., 1.], 3.)):
            with self.assertRaises(ValueError):
                layers([1., 2.], 1., q, cold=1., hot=2., slip=speed)

    def test_two_profiles_turn_in_one_cooling_bin(self):
        h = [0., .0013, .0025, .023, .1, .16, .3]
        q = [1500., .08, .08, .08, 8.5, .08, .08]
        fronts = layers(h, 1., q, cold=0., hot=.0025, slip=np.sqrt(1.995))
        assert_allclose([f.maximum for f in fronts], [.1199705, .1356438, .2012592],
                        rtol=1.e-6)
