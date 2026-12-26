"""ALE motion near a detached, radiatively cooling shell."""

import unittest

import jax.numpy as jnp
import numpy as np

from rincewind import budgets, mesh, radial, wind
from rincewind.bubble import bubble
from rincewind.clouds import Clouds
from rincewind.geometry import Flared, Fluted, Tabulated
from rincewind.outer_contact import propose
from rincewind.physics import COLD, Cooling, GAMMA
from rincewind.riemann import hllc


class OuterContact(unittest.TestCase):
    def setUp(self):
        self.n, self.k = 64, 32
        self.a, self.b, self.shock = 33, 41, 56
        self.x = jnp.linspace(30., 32., self.n+1)
        q = jnp.tile(jnp.array([1., 2., 1., 0.]), (self.n, 1))
        self.q = q.at[:self.k, 3].set(1.).at[self.a:self.b, 0].set(100.)
        self.target = self.x.at[self.b].add(.010)
        self.gravity = (0., 32.)

    def fit(self, q, shock=None):
        if shock is None:
            shock = self.shock
        return propose(self.x, q, self.target, self.a, self.b, shock, .01, self.gravity)

    def test_match_riemann_contact_and_leave_tracer_and_shock_alone(self):
        fit = self.fit(self.q)
        self.assertEqual(fit.target[self.b], self.x[self.b])
        self.assertTrue(np.all(np.diff(fit.target) > 0.))
        w = jnp.linspace(0., 1., self.n+1)
        after = fit.velocity(w)
        np.testing.assert_array_equal(w[:self.k+1], after[:self.k+1])
        np.testing.assert_array_equal(w[self.shock-1:], after[self.shock-1:])
        self.assertEqual(after[self.b], 2.)
        flux = hllc(self.q[self.b-1, :3], self.q[self.b, :3], after[self.b], GAMMA)
        np.testing.assert_allclose(flux, [0., 1., 2.], atol=1.e-12)

    def test_local_predictor_matches_full_reconstruction_in_gravity(self):
        for geometry in (None, Flared(30., 32.), Fluted(30., .5, 31.3, .05),
                         Tabulated(30., (30., 31.25, 31.35, 32.), (1., 2., 1., 1.))):
            with self.subTest(geometry=geometry):
                self.check_predictor(geometry)

    def check_predictor(self, geometry):
        r = radial.centers(self.x, geometry)
        q = self.q.at[:, 1].set(.1*(r-30.)).at[:, 2].set(1.+.1*(32.-r))
        gravity = (1., 32.)
        fit = propose(self.x, q, self.target, self.a, self.b, self.shock, .01, gravity, geometry=geometry)
        w = fit.velocity(jnp.zeros_like(self.x))
        self.assertEqual(fit.weight[self.b], 1.)
        _, F, _ = radial.rate(q, self.x, jnp.ones_like(w), w, gravity, None, geometry=geometry)
        self.assertAlmostEqual(float(F[self.b, 0]), 0., places=12)
        self.assertAlmostEqual(float(F[self.b, 2]), float(w[self.b]*F[self.b, 1]), places=12)

    def test_do_not_follow_shocks_or_an_unanchored_tracer(self):
        for q in (self.q.at[self.b+1, 1].set(-2.),
                  self.q.at[self.b+1, 2].set(10.),
                  self.q.at[self.b+1, 0].set(50.),
                  self.q.at[self.k, 3].set(.8)):
            np.testing.assert_array_equal(self.fit(q).target, self.target)
            np.testing.assert_array_equal(self.fit(q).weight, 0.)
        np.testing.assert_array_equal(self.fit(self.q, self.b+2).weight, 0.)
        # Keep following the sharper of the two faces as the first
        # warm cell cools through ten times the cutoff.
        for density, face in [(9., self.b), (11., self.b+1)]:
            fit = self.fit(self.q.at[self.b, 0].set(density))
            self.assertEqual(fit.face, face)
            self.assertEqual(fit.weight[face], 1.)

    def test_reject_fit_that_reverses_cell_order(self):
        # The base target is valid. Bringing face b back toward the origin
        # with the ramp would pull k+1 through the tracer.
        self.target = self.target.at[self.k+1].set(self.x[self.k]+1.e-5)
        self.assertTrue(np.all(np.diff(self.target) > 0.))
        fit = self.fit(self.q)
        np.testing.assert_array_equal(fit.target, self.target)
        w = jnp.linspace(0., 1., self.n+1)
        np.testing.assert_array_equal(fit.velocity(w), w)

    def test_release_contact_before_a_tracer_cell_collapses(self):
        # The ramp would leave just 2% of the requested first width.
        first = (self.target[self.b]-self.x[self.b]) / (.98*(self.b-self.k))
        narrow = self.target.at[self.k+1].set(self.x[self.k]+first)
        # The current mesh can also lag a well-spaced target.
        squeezed = self.x.at[self.k+1].set(self.x[self.k]+.02*jnp.diff(self.x)[self.k])
        w = jnp.linspace(0., 1., self.n+1)
        for x, target in [(self.x, narrow), (squeezed, self.target)]:
            self.assertTrue(np.all(np.diff(x) > 0.) and np.all(np.diff(target) > 0.))
            fit = propose(x, self.q, target, self.a, self.b, self.shock, .01, self.gravity)
            np.testing.assert_array_equal(fit.target, target)
            np.testing.assert_array_equal(fit.velocity(w), w)
        # A thin cell outside the ramp does not release this contact.
        self.x = self.x.at[1].set(self.x[0]+.02*jnp.diff(self.x)[0])
        self.assertEqual(self.fit(self.q).weight[self.b], 1.)

    def test_true_cooling_front_can_advance(self):
        # The reference is nearly isochoric on this short time interval.
        # With Lambda=B/sqrt(T), d(T**1.5/rho)/dt=-B above the cutoff.
        T = np.ones(self.n)
        T[self.a:self.b] = .01
        warm = slice(self.b, self.b+8)
        T[warm] = .2+.02*np.arange(8)
        rho = 1/T
        cut, B = .01, 30.
        cooling = Cooling.power_law(B, -.5, cut)
        q = self.q.at[:, 1].set(0.).at[:, 0].set(rho)
        state, src = wind.initial_state(self.x, q[:, :3], self.gravity, 30., 0., 0., 0.)
        U = state.U.at[:, 3].set(q[:, 3]*state.U[:, 0])
        state = state._replace(U=U, moving=budgets.initial(self.x, U, 0, self.gravity, cooling, .2))

        def motion(t, x, q):
            _, a, b, shock = mesh.shell_bounds(q, .2, cut)
            w = propose(x, q, x, a, b, shock, cut, self.gravity).velocity(jnp.zeros_like(x))
            return w, jnp.inf, lambda dt: x+dt*w

        self.assertEqual(self.fit(q).weight[self.b], 1.)
        step = wind.timestepper(motion, src, 0., self.gravity, None, cooling, None, .35, .2, self.n//3)
        times = np.linspace(0., .0013, 41)
        states = [s for s, _ in wind.integrate(times, state, step, None, [], None, np.inf)]
        crossing = (T[warm]**1.5-(COLD*cut)**1.5)/(rho[warm]*B)
        expected = self.b+(crossing[:, None] < times).sum(axis=0)
        self.assertEqual(expected[-1]-self.b, 4)
        np.testing.assert_array_equal([s.moving.faces[3] for s in states], expected)
        self.assertGreater(abs(states[-1].x[self.b]-self.x[self.b]), 1.e-9)

    def test_active_wind_and_budgets(self):
        for geometry in (None, Flared(1., .5)):
            with self.subTest(geometry=geometry):
                self.check_wind(geometry)

    def check_wind(self, geometry):
        run = bubble(10., 30., 8., n=128, end=1.6, frames=8, moving_budgets=True,
                     turbulence=True, shell_cells=12, outer_contact=True, geometry=geometry)
        self.assertTrue(run["outer_contact"])
        pin = run["outer_contact_face"]
        self.assertEqual(pin[0], -1)
        self.assertTrue(np.any(pin > 0))
        offset = pin[pin > 0]-run["moving_faces"][pin > 0, 3]
        self.assertTrue(np.all((offset == 0) | (offset == 1)))
        self.assertTrue(np.all(np.diff(run["edges"], axis=1) > 0.))
        self.assertLess(max(budgets.check_budgets(run).values()), 1.e-10)
        np.testing.assert_array_equal(run["turbulent_power"][run["turbulent_blocked"]], 0.)

    def test_restrict_to_validated_mesh(self):
        opts = dict(n=64, turbulence=True, shell_cells=12, outer_contact=True)
        for change in (dict(shell_cells=0), dict(shell_cells=3), dict(inflow_cells=1),
                       dict(conductivity=.01), dict(outer_contact=-1),
                       dict(clouds=Clouds(.001, .3, 1.e-5, .01))):
            with self.assertRaisesRegex(ValueError, "outer_contact"):
                wind.simulate(**(opts | change))
