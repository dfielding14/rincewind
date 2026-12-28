"""Independent solutions for reactions with prescribed gas and radiation."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import expm

from rincewind.radhydro import hydrogen, plasma
from study.halo_response import rate_matrix, thermal_rates
from test_radhydro_charge import inputs


class IonTimes(unittest.TestCase):
    def test_hydrogen_relaxes_exponentially(self):
        p = hydrogen()
        light = np.full_like(p.photon, 1.e4)
        temperatures = np.array([9.e3, 3.e4, 2.e5])
        matrices = rate_matrix(p, 1, temperatures, .1, light)
        for T, Q in zip(temperatures, matrices):
            rise = .1*np.interp(np.log10(T), p.logT, p.impact[:, 0]) + p.sigma[0] @ light
            fall = .1*np.interp(np.log10(T), p.logT, p.alpha[:, 1])
            x = expm(Q / (rise+fall)) @ [0., 1.]
            assert_allclose(x[0], fall / (rise+fall) * (1-np.exp(-1.)))
            assert_allclose(x.sum(), 1.)

    def test_double_ionization_counts_one_event(self):
        table = inputs()
        table["sigma"][2, 0] = 1.e-18
        table["sigma2"][2, 0] = 3.e-18
        p = plasma(table, np.zeros((2, 5, 2)))
        Q = rate_matrix(p, 2, 1.e5, 0., [1.e18])
        assert_allclose(Q @ [1., 0., 0.], [-4., 1., 3.])
        with self.assertRaises(ValueError):
            rate_matrix(p, 8, 1.e5, 0., [1.e18])

        _, loss = thermal_rates(p, 2, 1.e5, 0., [1.e18])
        binding = p.binding[2:]
        absorbed = 4.*p.photon[0]*p.weight[2]
        assert_allclose(loss[0], binding[1]+3*binding[2]-4*binding[0]-absorbed)

    def test_absorbed_energy_splits_between_heat_and_ionization(self):
        p = hydrogen()
        flux = np.full_like(p.photon, 1.e4)
        Q, loss = thermal_rates(p, 1, 1.e4, 0., flux)
        ionization = Q[1, 0] * (p.binding[1]-p.binding[0])
        absorbed = (p.photon*flux) @ p.sigma[0] * p.weight[0]
        self.assertGreater(ionization, 0.)
        self.assertLess(loss[0], 0.)
        assert_allclose(loss, [ionization-absorbed, 0.])

    def test_dark_equilibrium_recovers_emitted_cooling(self):
        p = hydrogen()
        T = np.array([2.e4, 3.e5])
        ne = np.array([[.01], [1.], [100.]])
        Q, loss = thermal_rates(p, 1, T, ne, np.zeros_like(p.photon))
        self.assertEqual(loss.shape, (3, 2, 2))
        neutral = Q[..., 0, 1] / (Q[..., 0, 1]+Q[..., 1, 0])
        x = np.stack((neutral, 1.-neutral), axis=-1)
        emission = np.stack([np.interp(np.log10(T), p.logT, q)
                             for q in p.power.T], axis=-1)
        expected = (x*emission*p.weight).sum(axis=-1)*ne
        assert_allclose((x*loss).sum(axis=-1), expected, rtol=1.e-12)
