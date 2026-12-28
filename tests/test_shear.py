"""Analytic profiles, residence times and distinct paths across a cooling dip."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.shear import layers


class ShearLayers(unittest.TestCase):
    def test_constant_loss(self):
        front, = layers([1., 4.], 1., 2., cold=np.float32(1.),
                        hot=np.float32(4.), slip=np.float32(2.))
        y = front.fraction
        assert_allclose(front.enthalpy, 1. + 3.*y**2)
        assert_allclose([front.available, front.time, front.thin_time], [5., 5., 25./12.])
        assert_allclose([front.light.sum(), front.light @ y], [1., 1./3.])
        assert_allclose([front.wind_time, front.cloud_time], [5./6., 5./3.])
        assert_allclose([front.width(.2), front.speed(.2)], [.5, .2])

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
        for w in (np.pi, np.pi + 1.e-8, 3.6):
            a = h / (1. - np.cos(w))
            q0 = 2.*k + a*w**2
            table = [0., h, q0/w**2, .3]
            loss = [q0, q0-w*w*h, 0., 0.]
            front, = layers(table, 1., loss, cold=0., hot=h, slip=np.sqrt(2.*k))
            assert_allclose(front.enthalpy, a*(1. - np.cos(w * front.fraction)), atol=1.e-11)
            assert_allclose(front.maximum, 2.*a)
            assert_allclose(front.time, 1.)

    def test_cooling_minimum_gives_distinct_profiles(self):
        h = np.array([0., .0001, .00025, .001, .1, .3])
        loss = np.array([2., .1, 300., 0., 0., 0.])
        density = np.array([1.e5, 3000., 500., 100., 1., .5])
        result = layers(h, density, loss, cold=0., hot=.1, slip=np.sqrt(1.8))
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
