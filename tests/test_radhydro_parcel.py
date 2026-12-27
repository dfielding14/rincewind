"""A fixed-pressure parcel is an independent diagnostic of a mixing law."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.radhydro import hydrogen, parcel
from rincewind.radiation.atoms import K_B


class ParcelTests(unittest.TestCase):
    def setUp(self):
        n = hydrogen()
        zero = np.zeros_like(n.alpha)
        self.net = n._replace(impact=zero, alpha=zero, power=zero)
        self.P = 1.e6*K_B

    def test_constant_cooling_with_compression(self):
        L = 1.e-23
        bands = np.zeros_like(self.net.bands)
        bands[:, 1, 0] = .5*L/self.net.photon[0]
        net = self.net._replace(power=np.full_like(self.net.power, L), bands=bands)
        x = np.array([0., 1.])
        seed, f = parcel.blend(net, (1.e6, x), (1.e4, x))
        assert_allclose(f, 1./11.)
        assert_allclose(seed.temperature, 1.e5)
        # Isobaric cooling at fixed charge with constant power per pair
        # decreases temperature squared linearly in time.
        duration = 2*parcel.CP*K_B**2*(1.e10-1.e8)/(L*self.P)
        z = parcel.follow(net, self.P, seed, target=1.e4, limit=2*duration, tol=1.e-9)
        self.assertTrue(z["hit"])
        assert_allclose(z["time"][-1], duration, rtol=2.e-7)
        assert_allclose(z["density"][-1]/z["density"][0], 10.)
        assert_allclose(z["emitted"]/z["enthalpy"][0], 1.-z["temperature"]/1.e5, atol=1.e-13)
        survival = np.exp(-z["time"][1:]/duration)
        light = parcel.spectrum(net, z, survival, by_ion=True)
        assert_allclose(light[0], 0.)
        assert_allclose(light[1] @ net.photon, .5*survival @ np.diff(z["emitted"]), rtol=3.e-4)

    def test_linear_photoionization_tracks_binding_cost(self):
        net = self.net
        light = np.zeros_like(net.photon)
        light[0] = 1.e6
        t = 1./(net.sigma[0] @ light)
        z = parcel.follow(net, self.P, (1.e4, [1., 0.]), target=1.e3,
                          limit=t, flux=light, tol=1.e-9)
        self.assertFalse(z["hit"])
        assert_allclose(z["ions"][:, 0], np.exp(-z["time"]/t), rtol=2.e-8)
        assert_allclose(z["enthalpy"]+z["binding"]-z["absorbed"], z["enthalpy"][0])
        self.assertEqual(z["emitted"][-1], 0.)

    def test_reject_unsupported_temperatures(self):
        with self.assertRaisesRegex(ValueError, "rate table"):
            parcel.follow(self.net, self.P, (1.e4, [1., 0.]), target=5., limit=1.)

    def test_dust_partition_and_ir_losses(self):
        from dust_inputs import plasma
        from rincewind import dust

        net = plasma()
        model = dust.mixture(net, sizes=2)
        neutral = (net.electrons == 0.).astype(float)
        ions, grains = dust.seed(model, net, neutral)
        opts = dict(target=1.e4, limit=1.e10, grains=(model, grains))
        with self.assertRaisesRegex(ValueError, "same gram"):
            parcel.follow(net, self.P, (1.e5, neutral), **opts)
        q = parcel.follow(net, self.P, (1.e5, ions), **opts)
        self.assertGreater(q["emitted"][-1], 0.)
        assert_allclose(q["enthalpy"]+q["emitted"], q["enthalpy"][0])

    def test_sputtering_returns_each_element_to_the_gas(self):
        from dust_inputs import plasma
        from rincewind import dust

        net = plasma()
        model = dust.mixture(net, sizes=2, cooling=0.)
        neutral = (net.electrons == 0.).astype(float)
        ions, grains = dust.seed(model, net, neutral)
        P = 1.e7*K_B
        q = parcel.follow(net, P, (5.e6, ions), target=1.e4, limit=3.e13,
                          grains=(model, grains), sputter=True)
        self.assertFalse(q["hit"])
        self.assertTrue(np.all(q["dust_mass"][-1] == 0.))
        self.assertTrue(np.all(q["grain_count"][-1] == 0.))
        assert_allclose(q["ions"][-1], neutral, rtol=1.e-12, atol=1.e-14)
        solids = q["dust_mass"] @ model.nuclei / net.nuclei
        assert_allclose(q["ions"] @ net.members + solids, 1., atol=1.e-12)
        assert_allclose(q["enthalpy"]+q["emitted"], q["enthalpy"][0])
        self.assertLess(q["temperature"][-1], q["temperature"][0])
