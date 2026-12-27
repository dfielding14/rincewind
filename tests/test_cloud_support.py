"""Test acoustic response and the individual cloud virial ratio."""

import unittest

import numpy as np

from rincewind.clouds import Clouds
from rincewind.radhydro import CloudSeed, Medium, Wind, cloud_checks, hydrogen
from rincewind.radhydro.support import G, _binding


class CloudSupport(unittest.TestCase):

    def test_exact_gravity(self):
        # A uniform sphere gives the same energy for every subdivision.
        radius = np.array([0., .01, .2, .9, .99, 1.])
        mass = np.diff(radius**3, prepend=0.)
        self.assertAlmostEqual(_binding(mass, radius)/G, .6)
        # Put all the mass in a thin outer shell.
        w = _binding(np.array([0., 1.]), np.array([1.-1.e-12, 1.]))
        self.assertAlmostEqual(w/G, .5)

    def test_pressure_response(self):
        R, dt, u = 3.e18, 1.e11, 2.e6
        cloud = Clouds(0., 0., 1.e29, 1.e12)
        w = Wind(np.linspace(0., 2*R, 17), R, hydrogen(), mode="cie",
                 medium=Medium(clouds=cloud, layers=3))
        r = np.asarray(w.inputs.grid.center)
        seed = CloudSeed(1.e-24, velocity=u)
        def make(time):
            nH = np.exp(-r/R+.1*time/dt)
            return w.initial(nH, 1.e6, ions=[1., 0.], time=time, clouds=seed)

        first, state = make(0.), make(dt)
        fields = w.phases(state)
        crossing = fields["cloud_radius"]/np.sqrt(5./3.*cloud.temperature)
        rate = .1/dt-u/R
        # Heat exactly offsets the pressure increase along the trajectory.
        balancing = 1.5*cloud.temperature*fields["mass"][:, 1:].sum(1)*rate
        s = cloud_checks(w, state, previous=first, net_heat=balancing)
        np.testing.assert_allclose(s["sound_time"], crossing, rtol=1.e-12)
        np.testing.assert_allclose(s["adiabatic_motion"], -crossing*rate/5., rtol=1.e-11)
        np.testing.assert_allclose(s["required_motion"], 0., atol=1.e-13)
        # The test initialization prescribes constant cloud temperature.
        np.testing.assert_allclose(s["inferred_motion"], -crossing*rate/3., rtol=2.e-11)
        uniform = 5.*cloud.temperature*fields["cloud_radius"]/(G*1.e29)
        np.testing.assert_allclose(s["virial_ratio"], uniform, rtol=1.e-12)
        np.testing.assert_allclose(s["surface_volume_fraction"], w.options.medium.layers[-1])
        self.assertTrue(np.all(s["freefall_time"] > 0.))
        with self.assertRaisesRegex(ValueError, "earlier"):
            cloud_checks(w, first, previous=state)
        empty = w.initial(np.ones_like(r), 1.e6, ions=[1., 0.])
        with np.errstate(divide="raise", invalid="raise"):
            self.assertTrue(np.isnan(cloud_checks(w, empty)["virial_ratio"]).all())
