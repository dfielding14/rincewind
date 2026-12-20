import jax.numpy as jnp
import numpy as np
import pytest

from movingmesh.riemann import conserved, hllc, primitive


GAMMA = 1.4


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_equal_states(dim):
    normal = jnp.ones(dim) / np.sqrt(dim)
    velocity = jnp.arange(1., dim + 1.)
    q = jnp.array([1.25, *velocity, 0.85])
    u = conserved(q, GAMMA)
    np.testing.assert_allclose(primitive(u, GAMMA), q, rtol=1e-6)
    vn = velocity @ normal
    for speed in (-3., vn, 9.):
        expected = (vn - speed) * u + jnp.array([0., *(q[-1] * normal), q[-1] * vn])
        np.testing.assert_allclose(hllc(q, q, normal, speed, GAMMA), expected, atol=2e-6)


def test_moving_contact_with_shear():
    left = jnp.array([2., 0.7, 3., 1.])
    right = jnp.array([0.4, 0.7, -2., 1.])
    flux = hllc(left, right, jnp.array([1., 0.]), 0.7, GAMMA)
    np.testing.assert_allclose(flux, [0., 1., 0., 0.7], atol=1e-7)


def test_supersonic_upwind():
    left = jnp.array([1., 5., 1.])
    right = jnp.array([2., 6., 0.5])
    for speed, upwind in ((1., left), (10., right)):
        flux = hllc(left, right, jnp.ones(1), speed, GAMMA)
        expected = (upwind[1] - speed) * conserved(upwind, GAMMA)
        expected += jnp.array([0., upwind[-1], upwind[-1] * upwind[1]])
        np.testing.assert_allclose(flux, expected, rtol=1e-6)


def test_galilean_boost():
    left = jnp.array([[1., -0.2, 0.5, 1.], [2., 0., -0.4, 0.5]])
    right = left[::-1]
    n = jnp.array([[0.6, 0.8], [-0.8, 0.6]])
    speed = jnp.array([0.15, -0.3])
    boost = jnp.array([0.7, -0.4])
    flux = hllc(left, right, n, speed, GAMMA)
    boosted = hllc(left.at[:, 1:-1].add(boost), right.at[:, 1:-1].add(boost),
                   n, speed + n @ boost, GAMMA)
    expected = flux.at[:, 1:-1].add(flux[:, :1] * boost)
    expected = expected.at[:, -1].add(flux[:, 1:-1] @ boost + 0.5 * flux[:, 0] * (boost @ boost))
    np.testing.assert_allclose(boosted, expected, atol=2e-6)


def test_symmetric_strong_rarefaction_uses_hlle():
    left, right = jnp.array([1., -4., 0.4]), jnp.array([1., 4., 0.4])
    flux = hllc(left, right, jnp.ones(1), 0., GAMMA)
    np.testing.assert_allclose(flux, [0., 0.4 - 4 * np.sqrt(GAMMA * 0.4), 0.], atol=2e-6)
