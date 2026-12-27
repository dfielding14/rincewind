"""Closed-cloud estimates from grain area and photon number."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from dust_inputs import plasma
from rincewind import dust
from rincewind.clouds import Clouds
from rincewind.radhydro import CloudSeed, Medium, Wind, h2


class MoleculeTests(unittest.TestCase):
    def test_formation(self):
        R = h2.formation(100., 10., 1.e-21)
        assert_allclose(R, 4.27e-17, rtol=.002)
        assert_allclose(h2.formation(100., 10., 2.e-21, efficiency=[0., .5]), [0., R])
        with self.assertRaises(ValueError):
            h2.formation(100., 10., 1.e-21, efficiency=1.01)

    def test_dark_sphere(self):
        t = np.array([0., 1.e7, 3.e13])
        lo, hi = h2.bounds(t, 1.e3, 3.e-17, 1.e21, 0., ion_max=.1, f0=.2)
        unpaired = np.exp(-6.e-14*t)
        assert_allclose(lo, .9-.7*unpaired)
        assert_allclose(hi, 1.-.8*unpaired)

    def test_primary_photon_limit(self):
        # Without grains, every primary photon can remove at most two H nuclei.
        r, n, t, F = 1.e18, 1.e3, 1.e10, 1.e9
        budget = 2.*t*F*np.pi*r**2 / (4.*np.pi*r**3*n/3.)
        lo, hi = h2.bounds(t, n, 0., 2*r*n, F, ion_max=0., f0=1.)
        assert_allclose(1.-lo, budget)
        self.assertEqual(hi, 1.)
        self.assertEqual(h2.bounds(t, n, 1.e-17, 2*r*n, F, ion_max=0.)[0], 0.)
        with self.assertRaises(ValueError):
            h2.bounds(t, n, 0., 0., F, ion_max=0.)

    def test_area_from_occupied_and_empty_clouds(self):
        net = plasma()
        a = 1.e-5
        k = np.zeros((1, 2, len(net.photon)))
        grains = dust.mixture(net, sizes=[a], optics=dust.Optics(np.array([a]), k, k, k))
        clouds = Clouds(0., 1.e6, 1.e29, 7.e11)
        wind = Wind([0., 1.e18, 2.e18], 1.e18, net, medium=Medium(clouds=clouds, dust=grains))
        q = wind.phases(wind.initial(.1, 1.e6, clouds=CloudSeed(1.e-26, temperature=100.)))
        area = h2.grain_area(q, wind.inputs.medium.grains)
        expected = np.pi*a*a*q["grain_count"].sum(-1)/(q["mass"]*net.nuclei[0])
        assert_allclose(area, expected, rtol=1.e-12)
        self.assertTrue(np.all(area[:, 1] > 0.))
        empty = wind.phases(wind.initial(.1, 1.e6))
        assert_allclose(h2.grain_area(empty, grains)[:, 1], 0.)
