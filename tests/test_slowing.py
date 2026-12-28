"""Finite-column ion trajectories, with independent limits and integrals."""

import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.linalg import expm
from scipy.special import gammainc
from scipy.stats import skellam

from rincewind.radhydro import slowing
from rincewind.radhydro.interface_cx import Table
from rincewind.radiation.atoms import K_B, M_H


def table():
    """One photon in a distinct line per capture, plus bolometric energy."""
    sigma = 1.e-15*np.array([4., 6., 4.])
    energy = np.array([2.e-11, 9.e-10, 1.e-9])
    partial = sigma[:, None]*np.column_stack((np.ones(3), energy, np.eye(3)))
    return Table(np.arange(9), 16.*M_H, np.log([1.e8]), partial[None, ...],
                 np.eye(3), energy, energy, 1.e15, 1.)


def integrated(mass, speed, temperature, column):
    """Coulomb range by adaptive integration from the thermal cutoff."""
    targets = np.array([slowing.M_E, M_H, 4.*M_H])
    cut = 3.*np.sqrt(K_B*temperature/mass)/speed

    def slope(u):
        x = targets*(u*speed)**2/(2.*K_B*temperature)
        w = column*(1./mass+1./targets)*gammainc(1.5, x)
        return mass*speed**4*u**3/(4.*np.pi*20.*slowing.E2**2*w.sum())

    return quad(slope, min(1., cut), 1.)[0]


class SlowingTests(unittest.TestCase):
    def test_range(self):
        speed = 1.e7*np.array([.5, 1., 3., 8., 20., 40.])
        T = 1.e4
        N = 1.e15*np.array([1., .8, .4])
        for mass in (M_H, 16.*M_H):
            exact = [integrated(mass, v, T, N) for v in speed]
            for grid, tol in [(12, .025), (96, .0004)]:
                path = jax.jit(slowing.coulomb, static_argnames="grid")(
                    mass, speed, T, N, grid=grid)
                assert_allclose(path.total[:, 0], exact, rtol=tol)
                u = jax.jit(slowing.Range.ratio)(path, path.cost)
                assert_allclose(u, 1.-path.step*np.arange(grid+1), atol=1.e-12)
        ion = jax.jit(slowing.ion)
        self.assertEqual(ion(M_H, 1, 1.e7, 1.e4, N), 0.)
        self.assertEqual(ion(M_H, 0, 1.e7, 1.e4, N), 1.)
        self.assertEqual(ion(M_H, 1, 1.e6, 1.e4, N*0.), 1.)

    def test_oxygen_without_drag(self):
        atomic = table()
        column = np.geomspace(1.e12, 1.e17, 25)
        sigma = atomic.cross[0, :, 0]
        Q = np.diag(sigma, 1)-np.diag(np.r_[0., sigma])
        exact = np.stack([expm(c*Q) for c in column])
        for nodes, atol in [(2, .008), (4, .0005)]:
            step = jax.jit(slowing.oxygen, static_argnames="nodes")(
                atomic, 1.e8, 1.e4, column, np.zeros(3), nodes=nodes)
            assert_allclose(step.returned, exact, atol=atol)
            assert_allclose(step.deposited, 0.)
            assert_allclose(step.light, step.light_first)
            assert_allclose(step.light, step.light_second)
            assert_allclose(step.energy, step.returned)
            assert_allclose(step.momentum, step.returned)

    def test_critical_speed(self):
        column = np.geomspace(1.e12, 1.e17, 21)[:, None]*np.array([1., .8, .4])
        for m, q in [(M_H, 1), (4.*M_H, 2), (16.*M_H, 8)]:
            threshold = jax.jit(slowing.critical_speed)(m, q, 1.e4, column)
            ion = jax.jit(slowing.ion)
            assert_allclose(ion(m, q, .9999*threshold, 1.e4, column), 0.)
            self.assertTrue(np.all(ion(m, q, 1.0001*threshold, 1.e4, column) > 0.))
        assert_allclose(jax.jit(slowing.critical_speed)(m, q, 1.e4, 0.*column), 0.)
        assert_allclose(jax.jit(slowing.critical_speed)(m, 0, 1.e4, column), 0.)

    def test_oxygen_charges_and_moments(self):
        v = np.geomspace(1.e6, 2.e8, 64)
        atomic = table()
        step = jax.jit(slowing.oxygen)(atomic, v, 1.e4, 5.e14, np.full(3, 5.e14),
                                       survival=.7)
        outcomes = step.returned+step.deposited
        assert_allclose(outcomes.sum(-2), 1., atol=1.e-15)
        q = np.arange(5, 9)
        assert_allclose(q-q @ outcomes, step.captures.sum(-2), atol=3.e-15)
        assert_allclose(step.light[:, 1:], step.captures, rtol=2.e-15)
        assert_allclose(step.light[:, 0], atomic.energy @ step.captures, rtol=2.e-15)
        for amount, first, second in [(step.returned, step.momentum, step.energy),
                                       (step.light, step.light_first, step.light_second)]:
            self.assertTrue(np.all((0. <= second) & (second <= first) & (first <= amount)))
            self.assertTrue(np.all(first**2 <= amount*second*(1.+1.e-14)))
        self.assertTrue(np.all(step.deposited >= 0.))

    def test_two_way_hydrogen(self):
        speed = 1.e8
        N = np.geomspace(1.e5, 1.e19, 18)
        sigma = slowing.hydrogen_cross(speed)
        x = .62
        charged = N[:, None]*np.array([1.-x, 1.-x, 0.])
        step = jax.jit(slowing.proton)(speed, 1.e4, N*x, charged, survival=.3, log=0.)
        net = -x*np.expm1(-N*sigma)
        first = -np.expm1(-N*x*sigma)
        assert_allclose(step.captures[:, 0, 0], net, rtol=2.e-15)
        assert_allclose(step.deposited.sum(-2)[:, 0], .7*first, rtol=2.e-15)
        assert_allclose(step.returned[:, 0, 0], .3*net, rtol=2.e-15)
        assert_allclose(step.energy, step.returned)
        assert_allclose((step.returned+step.deposited).sum(-2), 1.)

    def test_hydrogen_one_way_with_stopping(self):
        v, T = 4.e7, 1.e4
        neutral, charged = 1.e15, np.array([1.e16, 0., 0.])
        distance = integrated(M_H, v, T, charged)
        self.assertLess(distance, 1.)
        # No H+ targets. Exchange before stopping lets the neutral escape.
        net = -np.expm1(-slowing.hydrogen_cross(v)*neutral*distance)
        step = jax.jit(slowing.proton, static_argnames=("grid", "nodes"))(
            v, T, neutral, charged, grid=96, nodes=8)
        assert_allclose(step.returned[:, 0], [net, 0.], rtol=.0001)
        assert_allclose(step.deposited[:, 0], [0., 1.-net], rtol=.0001)
        self.assertTrue(0. < step.energy.sum() < step.momentum.sum() < net)

    def test_hydrogen_two_way_with_stopping(self):
        # To travel R while charged, compensate every forward exchange
        # along R by a reverse one along at most 1-R of neutral path.
        # The two counts on these separate clocks are independent Poisson.
        v = np.array([3.e7, 4.e7, 6.e7])
        neutral, charged = 5.e15, np.array([1.e16, 1.e16, 0.])
        R = np.array([integrated(M_H, speed, 1.e4, charged) for speed in v])
        self.assertTrue(np.all((0. < R) & (R < 1.)))
        cross = np.asarray(slowing.hydrogen_cross(v))
        exact = skellam.cdf(0, neutral*cross*R, charged[1]*cross*(1.-R))
        p = jax.jit(slowing.proton, static_argnames=("grid", "nodes"))(
            v, 1.e4, neutral, charged, grid=96, nodes=24)
        assert_allclose(p.deposited[:, 1, 0], exact, atol=.0002)
        assert_allclose(p.deposited[:, 0, 0], 0.)


if __name__ == "__main__":
    unittest.main()
