"""Compare coupled charge fluxes to exact solutions on steady profiles."""

import unittest
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose

from rincewind import shear


class Reactions(unittest.TestCase):
    def test_two_states(self):
        # Uniform density, one way recombination. The high state solves
        # X'' = k² X, X'(0) = r (X(0)-cold), X(1) = hot.
        k, cold, hot = 7., .05, .9
        for r in (0., 5., np.inf):
            lo = cold if r == np.inf else (k*hot/np.sinh(k)+r*cold)/(k/np.tanh(k)+r)
            deposit = lo + k*(hot-lo*np.cosh(k))/np.sinh(k)
            errors = []
            for n in (50, 200):
                y = (np.arange(n)+.5)/n
                layer = SimpleNamespace(fraction=y, mass=(1.-y)/n)
                solved = shear.react(layer, [1.-hot, hot], [1.-cold, cold],
                                     [[0., 0.], [k*k, 0.]], recycling=r)
                truth = (hot*np.sinh(k*y)+lo*np.sinh(k*(1.-y)))/np.sinh(k)
                errors.append(np.max(np.abs(solved.abundance[:, 1]-truth)))
                assert_allclose(solved.abundance.sum(1), 1.)
                assert_allclose(hot-solved.delivered[1], solved.transfers[1, 0])
            self.assertLess(errors[1], errors[0]/12.)
            assert_allclose(solved.surface[1], lo, rtol=4.e-4)
            assert_allclose(solved.delivered[1], deposit, rtol=4.e-4)
        self.assertLess(deposit, 0.)  # more captures than ions in the wind

    def test_cycle_on_a_shearing_profile(self):
        layer, = shear.layers([1., 4.], 1., 2., cold=1., hot=4., slip=2.)
        y = layer.fraction
        # One atom can change state many times and can jump two stages.
        q = layer.enthalpy[:, None, None]*np.array([[0., 1., .5], [3., 0., 1.], [0., 1., 0.]])
        cloud, wind = np.array([.1, .2, 0.]), np.array([0., 0., 1.])
        r = 3.
        out = shear.react(layer, wind, cloud, q, recycling=r)
        self.assertTrue((out.abundance >= 0.).all())
        assert_allclose(out.abundance.sum(1), y + (1.-y)*(1.+.3*r)/(1.+r))
        assert_allclose(out.delivered, (1.+r)*out.surface-r*cloud)
        flow = out.transfers
        assert_allclose(wind+flow.sum(0)-flow.sum(1), out.delivered)

    def test_repeated_nodes_and_passive_tracer(self):
        y = np.array([0., .3, .3, .7, 1.])
        layer = SimpleNamespace(fraction=y, mass=1.-y)
        x = shear.react(layer, [1., 0.], [0., 1.], 0.)
        assert_allclose(x.abundance[:, 0], y)
        assert_allclose(x.delivered, [1., 0.])
        assert_allclose(x.transfers, 0.)
        for q in ([[0., 1.], [-1., 0.]], 3.):
            with self.assertRaises(ValueError):
                shear.react(layer, [1., 0.], [0., 1.], q)


    def test_front_refinement_resolves_fast_reactions(self):
        # The cold edge consumes an ion within 1/k of the full y interval.
        k = 1.e4
        for n in (0, 1, 4):
            layer, = shear.layers([1., 4.], 1., 2., cold=1., hot=4., slip=0., refine=n)
            out = shear.react(layer, [0., 1.], [1., 0.], [[0., k**2/layer.time], [0., 0.]])
            assert_allclose(out.abundance.sum(1), 1., atol=1.e-13)
            # The exact uptake from a fixed cold boundary is k*coth(k)-1.
            if n == 0:
                self.assertLess(out.transfers[0, 1], k/2.)
        assert_allclose(out.transfers[0, 1], k-1., rtol=3.e-4)

