"""Checks of the layered transfer independently of any reaction solver."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from rincewind.radhydro.layers import geometry, transfer
from rincewind.radiation.clouds import sphere_shielding


solve = jax.jit(transfer)


class Transfer(unittest.TestCase):
    def test_layer_volume_and_homogeneous_mixture(self):
        grid = geometry([.9, .08, .02])
        f = grid.fraction[:, None]
        assert_allclose(grid.area.sum(), 1., atol=2.e-15)
        assert_allclose(3*grid.length @ grid.area, grid.fraction, rtol=2.e-15)
        depth = np.r_[0., np.geomspace(1.e-14, 1.e6, 401)]
        tau, L = np.broadcast_arrays(depth, f)
        light = solve(grid, tau, L)
        assert_allclose(light.escaped, sphere_shielding(depth), rtol=1.3e-4)
        assert_allclose((f*light.own).sum(0)[0], 3/8, rtol=1.e-4)
        # A constant emissivity/opacity ratio gives this identity in every layer.
        assert_allclose(light.eta+light.own*tau, 1., rtol=4.e-15)


    def test_energy_and_momentum_in_a_mixed_cloud(self):
        grid = geometry([.5, .275, .15, .07, .005])
        f = grid.fraction[:, None]
        shape = (2, 3, len(f), 17)
        rand = np.random.default_rng(11)
        gas, dust, L = 10**rand.uniform(-8., 8., (3, *shape))
        tau = gas+dust
        eta, own, escaped = solve(grid, tau, L)
        # Explicit diameter-chord attenuation, independent of the two sweeps.
        A = grid.area @ (-np.expm1(-2*grid.length.T @ tau))
        assert_allclose((2/3)*(f*tau*eta).sum(-2), A, rtol=5.e-15)
        assert_allclose((f*tau*own).sum(-2)+escaped, L.sum(-2), rtol=5.e-15)
        # Two counterpropagating beams with rates through the disk of 3 and 2.
        forward, backward = 3., 2.
        dose = (2/3)*eta*(forward+backward)+own
        impulse = (2/3)*eta*(forward-backward)  # in photon momenta
        gas_rate = f*gas*dose
        dust_rate = f*dust*dose
        assert_allclose((gas_rate+dust_rate).sum(-2)+escaped,
                        A*(forward+backward)+L.sum(-2), rtol=5.e-15)
        assert_allclose((f*tau*impulse).sum(-2), A*(forward-backward), rtol=5.e-15)


    def test_opaque_core_with_transparent_glowing_envelope(self):
        r = .75
        grid = geometry([r**3, 1-r**3], order=16)
        k = np.array([[1.e12], [0.]])
        light = solve(grid, k, np.array([[0.], [1.]]))
        # Volume average of the solid angle free of the opaque core.
        eta = .5*(1+(1-r*r)**1.5/(1-r**3))
        assert_allclose(light.escaped, eta, rtol=1.e-11)
        assert_allclose((2/3)*light.eta[0]*k[0]*r**3, r**2, rtol=1.e-13)
        assert_allclose(light.own[0]*k[0]*r**3, 1-eta, rtol=1.e-11)


    def test_reciprocal_internal_light(self):
        grid = geometry([.7, .2, .1])
        k = np.broadcast_to([[0.], [3.], [9.]], (3, 3))
        field = solve(grid, k, np.eye(3))
        assert np.all(field.own > 0)
        assert_allclose(field.own, field.own.T, rtol=3.e-15)


    def test_transparent_depth_derivative_and_moving_volumes(self):
        grid = geometry([1.])

        def escaping(t):
            return transfer(grid, t*jnp.ones((1, 1)), jnp.ones((1, 1))).escaped[0]

        assert_allclose(jax.grad(escaping)(0.), -3/8, atol=1.e-14)

        def dynamic(f):
            return transfer(geometry(f, xp=jnp), np.array([[12.], [0.]]),
                            np.array([[0.], [1.]])).escaped[0]

        f = np.array([[.7, .3], [.99, .01]])
        moving = jax.jit(jax.vmap(dynamic))
        delta = np.array([1.e-6, 0.])
        finite_difference = (moving(f+delta)-moving(f-delta))/2.e-6
        assert_allclose(jax.vmap(jax.grad(dynamic))(f)[:, 0], finite_difference, rtol=1.e-6)


    def test_bad_volumes(self):
        for f in ([], [0.], [1., -1.], [np.nan]):
            with self.assertRaises(ValueError):
                geometry(f)
