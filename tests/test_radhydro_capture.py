"""Cooling and escape have different consequences for mass and luminosity."""

from dataclasses import replace
from types import SimpleNamespace
import unittest

import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from rincewind.cloud_laws import MixingParcel
from rincewind.clouds import Clouds
from rincewind.radhydro import CloudSeed, Medium, Wind, capture, hydrogen, interface
from rincewind.radiation.atoms import K_B


class CaptureTests(unittest.TestCase):
    def test_cooling_stalls_below_a_supplied_cutoff(self):
        net = hydrogen()
        net = net._replace(impact=np.zeros_like(net.impact))
        theta = K_B*net.nuclei[0]
        law = MixingParcel(partial_cooling=True)
        w = Wind([0., 1.e18, 2.e18], 1.e18, net, mode="cie",
                 cie_curve=([1.e4, 1.e9], [1.e-22, 1.e-22]),
                 medium=Medium(clouds=Clouds(0., 0., 1.e29, theta*1.e4, law=law)))
        T = np.array([9999., 10000.])
        x = np.array([[1., 0., 0.]]*2)
        P = 1.e6*K_B*np.ones_like(T)
        s = SimpleNamespace(passive_hot=x, passive_cold=x, pressure=P, confining=P,
                            rho=P/(theta*1.e6), temperature=theta*T, temperature_ratio=1.e6/T,
                            active=T > 0., present=T > 0., slip=1.e7, sigma=0., radius=1.e18)
        rates = interface.cooling_times(w.inputs, w.options, s)
        for key in ("inv_cold", "inv_capture"):
            self.assertEqual(rates[key][0], 0.)
            self.assertGreater(rates[key][1], 0.)
        self.assertGreater(rates["release"][0], .9)
        # Internal turbulent pressure lowers the cold density at fixed T.
        # The thermal capture path is evaluated at diffuse pressure.
        s.cold_pressure = .5*P
        supported = interface.cooling_times(w.inputs, w.options, s)
        assert_allclose(supported["inv_cold"], .5*rates["inv_cold"])
        for key in ("inv_capture", "inv_cool", "release"):
            assert_allclose(supported[key], rates[key])

    def test_short_lifetime_inside_one_interval(self):
        E = jnp.array([0., 1.])
        for fixed, exact in [(True, .001), (False, np.log1p(1000.)/1000.)]:
            _, q = capture.path(E, jnp.ones_like(E), E[-1], E[0], jnp.array(1000.), fixed)
            assert_allclose(q, exact, rtol=1.e-13)
        # Exponential growth of the loss cancels the decay of survival.
        t, q = capture.path(E, 2.-E, E[-1], E[0], jnp.array(1.), True)
        assert_allclose([t, q], np.log(2.))

    def test_no_radiation_when_cie_requires_extra_energy(self):
        E = jnp.array([1., 2., 3.])
        t, q = capture.path(E, jnp.ones_like(E), E[0], E[-1], jnp.array(1.), True)
        self.assertTrue(np.isinf(t))
        self.assertEqual(q, 0.)

    def test_sharp_transition_respects_probability_bounds(self):
        E = jnp.array([1., 2.])
        hazard = jnp.logspace(-3, 5, 21)
        t, q = capture.path(E, jnp.array([1.e4, 1.]), E[-1], E[0], hazard)
        self.assertTrue(np.all(q >= 1./(1.+t*hazard)))
        self.assertTrue(np.all(q <= 1.))

    def test_time_and_energy_for_exponential_cooling(self):
        E = jnp.geomspace(1., 1.e3, 37)
        a, b = jnp.array(432.), jnp.array(1.09)
        # dE/dt = -E, escape hazard 1. Survival to E is E/a.
        t, q = capture.path(E, E, a, b, jnp.array(1.), deterministic=True)
        assert_allclose(t, jnp.log(a/b), rtol=1.e-14)
        assert_allclose(q, (a+b)/(2*a), rtol=1.e-14)
        E = jnp.array([0., 1., 2.])
        # No mass reaches E=0, yet escaping parcels radiate on average half.
        t, q = capture.path(E, E, E[-1], E[0], jnp.array(1.), True)
        self.assertTrue(np.isinf(t))
        assert_allclose(q, .5)
        t, q = capture.path(E, E, E[-1]+1., E[0], jnp.array(1.))
        self.assertTrue(np.isinf(t))
        self.assertEqual(q, 0.)

    def test_fixed_composition_path_and_slip(self):
        net = hydrogen()
        net = net._replace(impact=np.zeros_like(net.impact))
        T, L = np.array([1.e2, 1.e9]), 1.e-22
        theta = 1.e4*K_B*net.nuclei[0]
        law = MixingParcel(cooling_path=True)
        m = Medium(clouds=Clouds(0., 0., 1.e29, theta, law=law))
        R = 1.e19
        wind = Wind(np.linspace(0., 2.*R, 11), R, net, mode="cie",
                    cie_curve=(T, np.full(2, L)), medium=m)
        x = np.array([[1., 0., 0.]])
        P = 1.e-10
        s = SimpleNamespace(passive_hot=x, passive_cold=x, pressure=np.array([P]),
                            present=np.array([True]), active=np.array([True]),
                            temperature=theta, rho=P/(100*theta),
                            temperature_ratio=100., slip=1.e8)
        for heat in (0., 1.):
            opt = replace(wind.options, medium=replace(m, slip_heat=heat))
            # The capture path starts at the mass-weighted total enthalpy.
            added = heat*10./121.*s.slip**2/(2*capture.CP)
            exact = capture.CP*((10*theta+added)**2-theta**2)/(2*P*net.nuclei[0]**2*L)
            time = 1./capture.fields(wind.inputs, opt, s)["inv_capture"]
            assert_allclose(time, exact, rtol=1.e-4)
        law = MixingParcel(partial_cooling=True, deterministic=True)
        wind = Wind(np.linspace(0., 2.*R, 11), R, net, mode="cie",
                    cie_curve=(T, np.full(2, L)),
                    medium=replace(m, clouds=replace(m.clouds, law=law)))
        start = wind.initial(.1, 1.e6, 1.e7, clouds=CloudSeed(1.e-26))
        end = wind.advance(start, 1.e9)
        steps = wind.transfers(end)
        self.assertGreater(steps["growth"], 0.)
        self.assertGreater(steps["partial_loss"], 0.)
        self.assertLess(steps["partial_loss"], steps["mixing_loss"])
        assert_allclose(wind.residuals(end)["energy"]/end.initial[2], 0., atol=1.e-12)

    def test_no_unassigned_heat(self):
        with self.assertRaisesRegex(ValueError, "slip_heat"):
            Medium(slip_heat=1.)
