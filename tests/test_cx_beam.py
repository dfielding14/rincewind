"""Independent solutions for the finite column and the returning oxygen."""

import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import expm

from rincewind.radhydro.cx_beam import captures, passage, population


class BeamTests(unittest.TestCase):
    def test_column(self):
        depth = np.geomspace(1.e-15, 1.e3, 18)
        sigma = [[.8, 1.5, 1.], [1., 1., 1.], [1., 1.+1.e-12, 1.-1.e-12],
                 [0., 1., 2.], [1., 0., 1.], [0., 0., 0.]]
        tau = np.multiply.outer(depth, sigma)
        P = np.array(jax.jit(passage)(tau))
        half = np.array(jax.jit(passage)(tau/2.))
        assert np.all(P >= 0.)
        assert_allclose(P.sum(-2), 1., atol=0., rtol=3.e-15)
        assert_allclose(P, half @ half, rtol=2.e-14, atol=1.e-290)
        for t, p in zip(tau.reshape(-1, 3), P.reshape(-1, 4, 4)):
            Q = np.diag(t, 1)-np.diag(np.r_[0., t])
            # Padé approximants of nearly coincident triangular rates can
            # lose accuracy during squaring. Use a small step and compose.
            n = max(1, int(t.max()))
            assert_allclose(p, np.linalg.matrix_power(expm(Q/n), n), rtol=1.e-11, atol=1.e-290)

        # Bare oxygen creates O VIII, O VII and O VI successively, with
        # first, second and third order probabilities at small column.
        count = captures(P[:, 0])[..., -1]
        a, b, c = tau[0, 0]
        assert_allclose(count[0], [a*b*c/6., b*c/2., c], rtol=1.e-13, atol=0.)
        assert_allclose(count[-1], 1., rtol=1.e-15)
        # Every decrease in charge uses one H atom.
        q = np.arange(5, 9)
        assert_allclose(captures(P).sum(-2), q-q @ P, atol=5.e-15)


    def test_competing_rates(self):
        rng = np.random.default_rng(42)
        x, up, down, jump, sink = rng.uniform(size=(5, 2, 9))
        returns = rng.uniform(size=(2, 4, 4))
        z = jax.jit(population)(x, up, down, jump, returns, sink)
        for i in range(len(x)):
            Q = np.diag(up[i, :-1], -1)+np.diag(down[i, 1:], 1)+np.diag(jump[i, :-2], -2)
            Q[5:, 5:] += np.triu(returns[i], 1)
            expected = np.linalg.solve(np.diag(1.+sink[i]+Q.sum(0))-Q, x[i])
            assert_allclose(z[i], expected, rtol=2.e-15)
        # Fast ionization and capture equilibrate without losing oxygen.
        big = 1.e30
        z = jax.jit(population)(x, up*big, down*big, jump*big, returns*big, sink)
        assert np.all(z >= 0.)
        assert_allclose((z*(1.+sink)).sum(1), x.sum(1), rtol=2.e-15)
