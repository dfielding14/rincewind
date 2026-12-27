"""Reaching the cloud temperature with pure growth or simultaneous stripping."""

from dataclasses import replace
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from rincewind.clouds import Clouds, Exchange, Sizes, rates
from rincewind.multiphase import CP, exchange, population
from rincewind.physics import GAMMA, Cooling, potential
from rincewind.radial import centers, primitives, volumes


class Condensation(unittest.TestCase):
    model = Clouds(0., 0., .01, 1., law="dutta25")
    gravity = (.3, 10.)
    cooling = Cooling.power_law(.03, 1., 1.)

    def setUp(self):
        self.x = jnp.array([1., 1.2])
        self.V = volumes(self.x)
        self.phi = float(potential(centers(self.x), *self.gravity)[0])

    def pair(self, T, vh, vc):
        U = self.V[:, None]*jnp.array([1., vh, T/(GAMMA-1)+.5*vh**2+self.phi, .8])
        C = population(.01*self.V, vc, self.x, self.gravity, self.model)
        return U, C.at[:, 3].set(.2*C[:, 0])

    def test_stop_in_predictor_or_final_update(self):
        # The first temperature crosses Tc in the predictor, the second
        # only in the final update. Test both with an independent mass law
        # integral, also allowing finite slip in the absence of loss and drag.
        for model, vh, vc in ((self.model, .37, .37),
                              (replace(self.model, f_mix=0., c_drag=0.), .37, -1.24)):
            step = jax.jit(lambda h, c, dt: exchange(h, c, self.x, dt, self.gravity, model, self.cooling))
            for T in (1.0002, 1.0005):
                U, C = self.pair(T, vh, vc)
                q = primitives(U, self.x, self.gravity)
                Mh, Mc = map(float, (U[0, 0], C[0, 0]))
                dt = .09*Mc/rates(q, C, model, self.cooling).grow[0]
                G = -Mh*np.expm1(-np.log(T)/(GAMMA-1))
                kinetic = .5*G*Mc/(Mc+G)*(vh-vc)**2
                thermal = (Mh*(T-1.)+G)/(GAMMA-1) - CP*G
                for steps in (1, 8):
                    h, c, rad, grown = U, C, 0., 0.
                    for _ in range(steps):
                        h, c, tally, peak = step(h, c, dt/steps)
                        self.assertLess(float(peak), model.step_fraction)
                        rad += float(tally.mix_radiated)
                        grown += float(tally.cloud_grown)
                    q = primitives(h, self.x, self.gravity)
                    self.assertAlmostEqual(float(q[0, 2]/q[0, 0]), 1., delta=1.e-13)
                    self.assertAlmostEqual(grown, G, delta=1.e-13)
                    self.assertAlmostEqual(rad, thermal+kinetic, delta=1.e-13)
                    energy = (CP + self.phi + .5*vh**2)*G - kinetic
                    np.testing.assert_allclose(c-C, [[G, G*vh, energy, .8*G, 0.]], atol=1.e-13)
                    np.testing.assert_allclose(h-U+(c-C)[:, :4], [[0., 0., -rad, 0.]], atol=1.e-13)
                    self.assertEqual(step(h, c, dt)[2].cloud_grown, 0.)

    def test_balanced_exchange_is_not_capped(self):
        model = replace(self.model, law=lambda s, m, table: Exchange(s.M, s.M))
        U, C = self.pair(1.0002, 0., 0.)
        h, c, tally, peak = exchange(U, C, self.x, .04, self.gravity, model, self.cooling)
        self.assertLess(float(peak), model.step_fraction)
        self.assertEqual(tally.cloud_grown, .04*C[0, 0])
        self.assertEqual(tally.cloud_shed, tally.cloud_grown)
        self.assertEqual(c[0, 0], C[0, 0])
        self.assertGreater(c[0, 3], C[0, 3])
        q = primitives(h, self.x, self.gravity)
        self.assertGreater(q[0, 2]/q[0, 0], model.temperature)

    def test_pure_growth_stops_at_mixed_cooling_cutoff(self):
        # The cloud stays at T=1. The table shuts off at Tmix=2,
        # so the hot donor follows its adiabat down to Th=4.
        from rincewind.cloud_sources import exchange_cells

        table = Cooling.power_law(.1, 0., 2.)
        model = replace(self.model, law="fb22", c_drag=0., f_mix=0.)
        U, C = self.pair(4.001, .37, -.6)
        q = primitives(U, self.x, self.gravity)
        dt = .09*C[0, 0]/rates(q, C, model, table).grow[0]
        expected = U[0, 0]*(1.-(4./4.001)**1.5)
        for T in (None, jnp.ones(1)):
            gas, cold, b, peak = exchange_cells(U, C, self.V, self.phi, dt, model, table, temperature=T)
            q = primitives(gas, self.x, self.gravity)
            self.assertLess(peak, model.step_fraction)
            self.assertAlmostEqual(float(q[0, 2]/q[0, 0]), 4., places=13)
            self.assertAlmostEqual(float(b.grow[0]), float(expected), places=13)
            np.testing.assert_allclose(gas-U+(cold-C)[:, :4], [[0., 0., -b.radiation[0], 0.]], atol=1.e-14)

    def test_roundoff_in_comoving_classes_preserves_stop(self):
        # With slow cooling, even a roundoff slip gives a measurable L/G.
        Tc = .01
        model = Clouds(0., 0., Sizes([1.e-7, 1.e-5], [.3, .7]), Tc, law="dutta25")
        table = Cooling.power_law(3.e-8, 0., Tc)
        step = jax.jit(lambda h, c: exchange(h, c, self.x, .074, self.gravity, model, table))
        for v in (0., .35, .72):
            h, _ = self.pair(1.0002*Tc, v, v)
            c = population(.05*self.V, v, self.x, self.gravity, model)
            after, _, tally, peak = step(h, c)
            self.assertLess(peak, model.step_fraction)
            self.assertGreater(tally.cloud_grown, 0.)
            q = primitives(after, self.x, self.gravity)
            self.assertAlmostEqual(float(q[0, 2]/q[0, 0]), Tc, delta=1.e-13)

    def test_opposing_streams_stop_together(self):
        Tc = .01
        model = Clouds(0., 0., Sizes([1.e-5, 1.e-3], [.5, .5]), Tc)
        table = Cooling.power_law(3., 0., Tc)
        step = jax.jit(lambda h, c, dt: exchange(h, c, self.x, dt, self.gravity, model, table))
        u, _ = self.pair(1.0002*Tc, 0., 0.)
        start = population(.05*self.V, jnp.array([[-.04], [.04]]), self.x, self.gravity, model)
        totals = []
        for n in (1, 32):
            h, c = u, start
            grown = shed = energy = 0.
            for _ in range(n):
                h, c, tally, peak = step(h, c, .0075/n)
                self.assertLess(peak, model.step_fraction)
                grown += tally.cloud_grown
                shed += tally.cloud_shed
                energy += tally.mix_radiated
            self.assertGreater(grown, shed)
            self.assertGreater(shed, 0.)
            q = primitives(h, self.x, self.gravity)
            self.assertAlmostEqual(float(q[0, 2]/q[0, 0]), Tc, delta=1.e-13)
            net = h-u+(c-start).sum(0)[:, :4]
            np.testing.assert_allclose(net, [[0., 0., -energy, 0.]], atol=1.e-14)
            totals.append([grown, shed, energy])
        np.testing.assert_allclose(totals[0], totals[1], rtol=5.e-5)

    def test_midpoint_can_switch_off_away_from_cutoff(self):
        model = replace(self.model, law=lambda s, m, table: Exchange(grow=s.M*(s.time == 0.)))
        U, C = self.pair(2., 0., 0.)
        h, c, tally, _ = exchange(U, C, self.x, .04, self.gravity, model, None)
        self.assertEqual(tally.cloud_grown, 0.)
        np.testing.assert_array_equal(h, U)
        np.testing.assert_array_equal(c, C)
