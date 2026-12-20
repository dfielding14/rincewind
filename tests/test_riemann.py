import jax.numpy as jnp
import numpy as np

from movingmesh.riemann import conserved, hllc, primitive


GAMMA = 1.4


def test_equal_states():
    q = jnp.array([1.25, 1., .85])
    u = conserved(q, GAMMA)
    np.testing.assert_allclose(primitive(u, GAMMA), q, rtol=1.e-13)
    for speed in (-3., 1., 9.):
        expected = (q[1]-speed)*u + jnp.array([0., q[2], q[2]*q[1]])
        np.testing.assert_allclose(hllc(q, q, speed, GAMMA), expected, atol=1.e-13)


def test_moving_contact():
    left, right = jnp.array([2., .7, 1.]), jnp.array([.4, .7, 1.])
    np.testing.assert_allclose(hllc(left, right, .7, GAMMA), [0., 1., .7], atol=1.e-13)


def test_supersonic_upwind():
    left = jnp.array([1., 5., 1.])
    right = jnp.array([2., 6., 0.5])
    for speed, upwind in ((1., left), (10., right)):
        flux = hllc(left, right, speed, GAMMA)
        expected = (upwind[1] - speed) * conserved(upwind, GAMMA)
        expected += jnp.array([0., upwind[-1], upwind[-1] * upwind[1]])
        np.testing.assert_allclose(flux, expected, rtol=1e-6)


def test_galilean_boost():
    left = jnp.array([[1., -.2, 1.], [2., 0., .5]])
    right = left[::-1]
    speed, boost = jnp.array([.15, -.3]), .7
    flux = hllc(left, right, speed, GAMMA)
    boosted = hllc(left.at[:, 1].add(boost), right.at[:, 1].add(boost), speed+boost, GAMMA)
    expected = flux.at[:, 1].add(flux[:, 0]*boost)
    expected = expected.at[:, 2].add(flux[:, 1]*boost+.5*flux[:, 0]*boost**2)
    np.testing.assert_allclose(boosted, expected, atol=1.e-13)


def test_symmetric_strong_rarefaction_uses_hlle():
    left, right = jnp.array([1., -4., 0.4]), jnp.array([1., 4., 0.4])
    flux = hllc(left, right, 0., GAMMA)
    np.testing.assert_allclose(flux, [0., 0.4 - 4 * np.sqrt(GAMMA * 0.4), 0.], atol=2e-6)
