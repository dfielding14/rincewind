"""Independent solutions for reactions with prescribed gas and radiation."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import expm

from rincewind.radhydro import hydrogen, plasma
from study.halo_response import rate_matrix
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
