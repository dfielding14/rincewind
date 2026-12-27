"""Cooling and escape have different consequences for mass and luminosity."""

from dataclasses import replace
from types import SimpleNamespace
import unittest

import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from rincewind.cloud_laws import MixingParcel
from rincewind.clouds import Clouds
from rincewind.radhydro import CloudSeed, Medium, Wind, capture, hydrogen
from rincewind.radiation.atoms import K_B


class CaptureTests(unittest.TestCase):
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

