"""Geometric cloud number rates and analytic constant-mass solutions."""

from dataclasses import replace
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from rincewind.clouds import Clouds, coupled_rates
from rincewind.multiphase import exchange, population
from rincewind.physics import GAMMA
from rincewind.population import BreakupCoagulation
from rincewind.radial import volumes


class CloudPopulation(unittest.TestCase):
    # chi=4, |w|=2, R0=.1, filling=.01. No interphase exchange.
    radius = .1
    gravity = (0., 1.)
    rule = BreakupCoagulation(.03, 2., .2)
    model = Clouds(0., 0., (4*np.pi/3)*4*radius**3, 1., f_mix=0., f_cool=0.,
                   c_drag=0., step_fraction=.25, population=rule)

    def test_gross_rates_and_volume_scaling(self):
        # Subdividing a shell with fractional counts preserves both rates.
        N = np.array([1., .75, .25, 1., 1., 0., 1.])
        M = self.model.mass*N
        M[-1] *= .3  # Below the breakup threshold, above destruction.
        V = np.where(N > 0., N, 1.)*self.model.mass/.04
        C = np.column_stack((M, 0*M, M, 0*M, N))
        q = np.tile([1., 2., 4., .5], (len(N), 1))
        q[3, 1] = 0.  # Comoving
        q[4, 0] = 4.  # Equal temperatures
        _, counts = coupled_rates(q, C, self.model, None, volume=V)
        np.testing.assert_allclose(counts.fragment, .18*np.array([1., .75, .25, 0., 0., 0., 0.]))
        np.testing.assert_allclose(counts.coagulate, .3*np.array([1., .75, .25, 1., 1., 0., .3**(2/3)]))
        with self.assertRaisesRegex(ValueError, "volume"):
            coupled_rates(q, C, self.model, None)
        _, off = coupled_rates(q, C, replace(self.model, population=BreakupCoagulation()), None)
        np.testing.assert_array_equal(off, 0.)

    def shell(self, model):
        x = jnp.array([0., 1.])
        V = volumes(x)
        U = V[:, None]*jnp.array([1., 2., 2.+4./(GAMMA-1), .5])
        C = population(.04*V, 0., x, self.gravity, model).at[:, 3].set(.01*V)
        return U, C, x

    def integrate(self, model, t, steps):
        U, C, x = self.shell(model)
        advance = jax.jit(lambda c, dt: exchange(U, c, x, dt, self.gravity, model, None))
        ratios = []
        for n in steps:
            c, net = C, 0.
            for _ in range(n):
                h, c, tally, peak = advance(c, t/n)
                net += float(tally.cloud_fragmented - tally.cloud_coagulated)
                self.assertLessEqual(float(peak), model.step_fraction)
                self.assertGreater(float(c[0, 4]), 0.)
            np.testing.assert_array_equal(h, U)
            np.testing.assert_array_equal(c[:, :4], C[:, :4])
            np.testing.assert_allclose(c[0, 4], C[0, 4] + net, rtol=1.e-13)
            ratios.append(float(c[0, 4]/C[0, 4]))
        return np.asarray(ratios)

    def test_second_order_against_exact_radius(self):
        # Coagulation alone gives dR/dt=.01. With both channels tuned to
        # cancel far above the cutoff, d(R^4)/dt=4*.01*R_cut^3.
        t, R0 = 2., self.radius
        for beta, R in [(0., R0+.01*t), (.03, (R0**4 + 4*.01*.4*R0**3*t)**.25)]:
            model = replace(self.model, population=replace(self.rule, fragment_efficiency=beta))
            exact = (R0/R)**3
            error = np.abs(self.integrate(model, t, (8, 16, 32))/exact - 1.)
            np.testing.assert_allclose(error[:-1]/error[1:], 4., atol=.2)
            self.assertLess(error[-1], 5.e-5)

    def test_breakup_saturates_above_destruction(self):
        # A smaller requested daughter floor cannot defeat destroy_fraction.
        rule = replace(self.rule, collision_speed=0., min_mass_fraction=.01)
        model = replace(self.model, population=rule, destroy_fraction=.2)
        ratio, = self.integrate(model, 60., (140,))
        self.assertLessEqual(ratio, 2.5)
        self.assertAlmostEqual(ratio, 2.5, places=8)
        # Simultaneous shedding can exhaust the capacity for breakup.
        M = model.mass*jnp.array([.3, .4, .5])
        np.testing.assert_allclose(rule.limit_fragment(1., M, 1., model), [0., 0., .25])

    def test_mergers_allow_breakup_at_cutoff(self):
        model = replace(self.model, population=replace(self.rule, min_mass_fraction=.5))
        U, C, x = self.shell(model)
        dt = .1
        _, c, tally, _ = exchange(U, C, x, dt, self.gravity, model, None)
        # At m=m_b only mergers act initially. At the midpoint N/N0=1-d
        # and the breakup taper 1-m_b/m equals d.
        d = .5*dt*.3
        removed = C[0, 4]*dt*.3*(1.-d)**(4/3)
        np.testing.assert_allclose(tally.cloud_coagulated, removed)
        np.testing.assert_allclose(tally.cloud_fragmented, d*removed)
        np.testing.assert_allclose(c[0, 4], C[0, 4] - (1.-d)*removed)

    def test_nonnegative_finite_coefficients(self):
        for name in vars(self.rule):
            for bad in (-1., np.inf, np.nan):
                with self.subTest(name=name, bad=bad), self.assertRaisesRegex(ValueError, name):
                    replace(self.rule, **{name: bad})
