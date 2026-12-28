"""Charge estimates and Coulomb slowing of grains in ionized gas."""

import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from dust_inputs import plasma
from rincewind import dust
from rincewind.dust import encounters, plasma_drag


class PlasmaDrag(unittest.TestCase):
    def test_charge_moments_against_discrete_collection(self):
        tau = 20.
        ion = .05
        gamma = np.array([0., .5, 4.])
        inv = .005
        z, var = jax.jit(plasma_drag._moments)(
            np.full(3, tau), ion, gamma[:, None], np.full((3, 1), inv))
        # Solve detailed balance on integer charges using orbit integrals.
        q = np.arange(-200, 201.)
        j = np.exp(encounters._rates(tau, 200))
        u = np.clip(1.-(q+1.)*inv, 0., 1.)
        for i, current in enumerate(gamma):
            up = ion*j + current*u**2*(3.-2.*u)
            logp = np.r_[0., np.cumsum(np.log(up[:-1]/j[-2::-1]))]
            p = np.exp(logp-logp.max())
            p /= p.sum()
            assert_allclose(z[i], p@q, rtol=.04)
            assert_allclose(var[i]+z[i]**2, p@(q*q), rtol=.06)
        self.assertLess(z[0], 0.)
        self.assertGreater(z[-1], 0.)

    def test_neutral_and_ionized_drag(self):
        net = plasma()
        k = np.full((1, 2, len(net.photon)), 1.e4)
        model = dust.mixture(net, sizes=[1.e-5], mixing=True, optics=dust.Optics([1.e-5], k, k, k))
        supply = plasma_drag.table(model)
        state = dust.grains(model, np.ones((2, 2)))
        n = np.zeros((2, len(net.weight)))
        n[:, :2] = [[100., 0.], [0., 100.]]
        coeff = jax.jit(plasma_drag.coefficients)(model, net, state, supply, np.zeros_like(k[0]), 8000., n)
        args = (model, state, 6.e5, 1.e19, 8000., 100., 0., n[:, 1])
        direct = dust.stokes(*args)
        charged = dust.stokes(*args, plasma=coeff)
        assert_array_equal(charged[0], direct[0])
        self.assertTrue(np.all(charged[1] < .1*direct[1]))
        self.assertTrue(np.all(coeff.rate(1.e7)[1] < .1*coeff.rate(0.)[1]))

    def test_unilluminated_hard_groups(self):
        moment = jax.jit(plasma_drag._moments)
        basic = moment(1., .05, np.array([1.e4]), np.array([.4]))
        extra = moment(1., .05, np.array([1.e4, 0.]), np.array([.4, 1.e-4]))
        assert_allclose(extra, basic, rtol=1.e-14)

    def test_cold_dark_discrete_limit(self):
        tau, ion = .001, .05
        z, var = jax.jit(plasma_drag._moments)(tau, ion, np.zeros(1), np.ones(1))
        # In darkness |Z| > 1 is exponentially rare at small tau.
        neutral = 1.+np.sqrt(np.pi/(2.*tau))
        attracted = (1.+1./tau)*(1.+np.sqrt(2./(tau+2.)))
        odds = neutral/attracted*(ion+1./ion)
        assert_allclose(z*z+var, odds/(1.+odds), rtol=2.e-14)
