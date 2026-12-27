"""Cloud photoionizations, recoil, thermal floors and radiative sticking."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.clouds import Clouds, Sizes
from rincewind.population import Sectional
from rincewind.radhydro import CloudSeed, Medium, Wind, hydrogen, intensity
from rincewind.radhydro.rays import C
from rincewind.radiation.atoms import K_B


class CoupledSources(unittest.TestCase):
    def test_each_absorbed_photon_ionizes_a_cloud_atom(self):
        net = hydrogen([13.61, 26.])
        zero = np.zeros_like(net.alpha)
        net = net._replace(alpha=zero, impact=zero, power=zero,
                           bands=np.zeros_like(net.bands))
        clouds = Clouds(0., 0., 1.e29, 8.e11, f_mix=0., f_cool=0., c_drag=0.)
        w = Wind(np.arange(6)*1.e18, 1.e18, net, photons=1.e44, field_tol=1.e-10,
                 medium=Medium(clouds=clouds, layers=3))
        s0 = w.initial(.5, 1.e6, ions=[0., 1.], clouds=CloudSeed(1.e-25))
        s = w.advance(s0, 1.e8)
        self.assertEqual(s.steps, 1)
        q = w.phases(s)
        protons = q["ions"][:, 1:, 1].sum()*net.weight[1]
        assert_allclose(protons, s.photons[2, 0], rtol=1.e-9)
        self.assertGreater(q["fractions"][1, -1, 1], q["fractions"][1, 1, 1])
        mass, p = np.asarray(s.medium.cold[0, :, :2]).T
        self.assertGreater(p.sum(), 0.)
        self.assertLess(p.sum(), s.energy[1]/C)
        assert_allclose(p.sum(), s.energy[2], rtol=1.e-8)
        assert_allclose(.5*np.sum(p*p/mass), s.energy[3], rtol=1.e-8)

    def test_prompt_light_is_visible_without_feedback(self):
        net = hydrogen([13.61, 80.])
        medium = Medium(clouds=Clouds(0., 0., 1.e28, 8.e11))
        wind = Wind([0., 1.e18, 2.e18], 1.e18, net, medium=medium, self_light=False)
        s = wind.advance(wind.initial(.1, 1.e6, 5.e7, clouds=CloudSeed(1.e-25)), 1.e4)
        prompt = s.medium.interface
        self.assertGreater(prompt.sum(), 0.)
        self.assertLessEqual(prompt.sum(0) @ net.photon, wind.transfers(s)["mixing_loss"]/s.time)
        assert_allclose(s.photons, 0.)
        assert_allclose(s.flux, 0.)
        quiet = s._replace(medium=s.medium._replace(interface=0.*prompt))
        self.assertGreater(intensity(wind, s, [1.e18])["wind"].sum(),
                           intensity(wind, quiet, [1.e18])["wind"].sum())

    def test_cloud_floor_survives_injection_and_pressure_work(self):
        net = hydrogen()
        clouds = Clouds(1.e15, 0., 1.e25, K_B*100.*net.nuclei[0])
        w = Wind(np.linspace(0., 2.e17, 6), 1.e17, net, mode="cie",
                 cie_curve=([1.e5, 1.e6], [1.e-23, 1.e-23]),
                 medium=Medium(clouds=clouds, layers=2, cloud_floor=300.))
        for seed in (None, CloudSeed(1.e-21, temperature=300.)):
            s = w.advance(w.initial(1.e4, 1.e6, clouds=seed), 1.e8)
            self.assertGreater(w.transfers(s)["cloud_floor"], 0.)
            q = w.phases(s)
            populated = q["mass"][:, 1:] > 0.
            assert_allclose(q["temperature"][:, 1:][populated], 300., rtol=1.e-10)
            assert_allclose(w.residuals(s)["energy"]/s.initial[2], 0., atol=1.e-12)

    def test_radiative_mergers_need_shock_cooling(self):
        net = hydrogen()
        clouds = Clouds(0., 0., Sizes((1.e28, 2.e28), (.5, .5)), 8.e11,
                        population=Sectional(stick_probability=.5, radiative_sticking=True),
                        f_mix=0., f_cool=0., c_drag=0.)
        seed = CloudSeed(1.e-25, [[-3.e6], [3.e6]])
        for cooling in (0., 1.e-22):
            w = Wind(np.arange(6)*1.e18, 1.e18, net, mode="cie",
                     cie_curve=([2.e4, 1.e8], [cooling, cooling]),
                     medium=Medium(clouds=clouds, layers=2))
            s = w.advance(w.initial(.2, 1.e6, clouds=seed), 1.e8)
            loss = w.transfers(s)
            self.assertEqual(loss["mergers"] > 0., cooling > 0.)
            self.assertEqual(loss["collision_loss"] > 0., cooling > 0.)
            assert_allclose(w.residuals(s)["energy"]/s.initial[2], 0., atol=1.e-12)
