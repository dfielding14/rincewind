"""Cold graphite charging, ion-selective deposition and neutralization."""

import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.linalg import expm

from dust_inputs import plasma
from rincewind import dust
from rincewind.dust import encounters
from rincewind.dust.charging import _retention
from rincewind.radhydro import charge
from rincewind.radiation.atoms import EV

react = jax.jit(dust.react)
impacts = jax.jit(dust.impacts)


class Carbon(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        n = cls.net = plasma(np.array([3., 12., 24., 80.])*EV)
        cls.base = dust.mixture(n, sizes=[5.e-7, 3.e-6], sticking=(.5, 0.))
        ions = 1.e35*(n.electrons == 0.)
        ions[2:5] *= .5
        ions[3:5] = 4.e34, 1.e34  # C+ and C2+
        cls.ions, cls.state = dust.seed(cls.base, n, ions)

    def model(self, *, mixed=False, **kwargs):
        m = self.base._replace(edges=np.r_[0., self.base.size[:2]]) if mixed else self.base
        return dust.charged(m, self.net, **kwargs)

    def test_three_dark_charge_states(self):
        t, i = .01, np.array(.025)
        neg, zero, pos = np.exp(encounters._rates(t, 1))
        assert_allclose(zero, 1.+np.sqrt(np.pi/(2.*t)))
        self.assertLess(pos, 1.e-20)
        p = np.array([zero/(i*neg), 1., i*zero/neg])
        expected = p @ [neg, zero, pos]/p.sum()
        assert_allclose(encounters._average(t, i, np.array(0.)), expected, rtol=5.e-10)

    def test_spectrum_and_radius(self):
        m = self.model(neutral=1., ion=1.)
        rates = lambda f: impacts(m, self.net, self.ions, self.state, 100., 50., f)
        a, dark = rates(0.)
        _, low = rates(np.array([1.e12, 0., 0., 0.]))
        _, uv = rates(np.array([0., 1.e12, 0., 0.]))
        assert_array_equal(dark, low)
        self.assertGreater(dark[0]/a[0], dark[1]/a[1])
        self.assertGreater(dark[1]/a[1], 5.)
        self.assertTrue(np.all(uv < 1.e-5*a))

    def test_initially_neutral_gas(self):
        m, n = self.model(neutral=.1, ion=.1), self.net
        x, g = dust.seed(m, n, 1.e35*(n.electrons == 0.))
        k, dark = impacts(m, n, x, g, 100., 50., 0.)
        _, uv = impacts(m, n, x, g, 100., 50., 1.e8)
        self.assertTrue(np.all(dark > k))
        assert_array_equal(uv, 0.)

    def test_competition_and_equal_rates(self):
        keep = .29
        for x, y in [(3., .2), (0., 3.), (.5, .5), (2., 2.+1.e-12), (1., 0.), (2., 300.)]:
            a, b, gain = _retention(.6, .3, x, y, keep)
            matrix = np.array([[-x, (1.-keep)*y], [0., -y]])
            assert_allclose([.6-a, .3-b], expm(matrix) @ [.6, .3], atol=1.e-14)
            assert_allclose(gain + keep*b, a+b, atol=1.e-14)

    def test_deposition_competes_with_auger_and_recombination(self):
        n = self.net
        x = np.asarray(self.ions)[None, :]/1.e35
        up, jump, down, sink = np.zeros((4, *x.shape))
        up[0, 2:4] = [1., 2.]
        jump[0, 2] = 3.
        down[0, 3:5] = [4., 5.]
        sink[0, 2:4] = [.2, .7]
        matrix = np.array([[-4.2, 4., 0.], [1., -6.7, 5.], [3., 2., -5.]])
        at = charge.interval(n.logT, np.array([100.]))
        for dt in (.01, 1.e5):
            y = charge.advance(n, x, np.ones(1), at, (up, jump), dt, (0., down),
                               depleted=True, survive=1./(1.+dt*sink))
            expected = np.linalg.solve(np.eye(3)-dt*matrix, x[0, 2:5])
            assert_allclose(y[0, 2:5], expected, rtol=1.e-13)
            assert_allclose((y*(1.+dt*sink)) @ n.members, x @ n.members)

    def test_ions_return_with_zero_growth(self):
        m, n = self.model(neutral=0., ion=0., return_neutral=1.), self.net
        x, g = self.ions, self.state
        y, end, E = react(m, n, x, g, 1.e16, 1.e5, 50., 1., flux=0.)
        assert_array_equal(end.mass, g.mass)
        assert_allclose(y[2], x[2]+x[3])
        assert_allclose(y[3], 0.)
        assert_allclose(E, x[3]*n.binding[3])
        assert_array_equal(y[4:], x[4:])

    def test_conservation_and_selective_depletion(self):
        x, g, n = self.ions, self.state, self.net
        for mixed in (False, True):
            m = self.model(mixed=mixed, neutral=0., ion=.4, return_neutral=.2)
            for dt in (1.e8, 1.e17):
                y, end, E = react(m, n, x, g, dt, 1.e5, 50., 1., flux=0.)
                assert_allclose(y @ n.members + dust.solid(m, n, end), 1.e35, rtol=2.e-14)
                assert_allclose(y @ n.binding + E, x @ n.binding, rtol=1.e-14)
                assert_array_equal(y[4:], x[4:])
                self.assertEqual(y.min(), 0.)
                self.assertGreater(y[2], x[2])
                self.assertGreater(end.mass.sum(), g.mass.sum())

    def test_neutral_hydrogen_return(self):
        m = self.model(neutral=0., ion=0., hydrogen=.75)
        n, g = self.net, self.state
        x = self.ions.at[0].multiply(.9).at[1].set(.1*self.ions[0])
        _, k = impacts(m, n, x, g, 1.e5, 50., 0.)
        dt = 1./(k.sum()*.75*np.sqrt(12.))
        y, end, E = react(m, n, x, g, dt, 1.e5, 50., 1., flux=0.)
        assert_allclose(y[1], x[1]*np.exp(-1.))
        assert_allclose(y[:2].sum(), x[:2].sum())
        assert_array_equal(y[2:], x[2:])
        assert_array_equal(end.mass, g.mass)
        assert_allclose(E, (x[1]-y[1])*n.binding[1])

    def test_hot_phase_and_invalid_controls(self):
        m = self.model(neutral=1., ion=.9)
        def run(model):
            return react(model, self.net, self.ions, self.state, 1.e12, 1., 1.e7, 1., flux=0.)
        for x, y in zip(jax.tree.leaves(run(m)), jax.tree.leaves(run(self.base))):
            assert_allclose(x, y)
        with self.assertRaisesRegex(ValueError, "flux"):
            dust.react(m, self.net, self.ions, self.state, 1., 1., 50.)
        with self.assertRaises(ValueError):
            self.model(neutral=.1, ion=1.1)
