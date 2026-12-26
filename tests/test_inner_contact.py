"""Contacts on both sides of a detached, radiatively cooling shell."""

import unittest

import jax.numpy as jnp
import numpy as np

from rincewind import budgets, mesh, radial, wind
from rincewind.advance import hydro_step
from rincewind.bubble import bubble
from rincewind.outer_contact import propose, propose_inner, stage_motion
from rincewind.physics import COLD, Cooling
from rincewind.turbulence import Turbulence


class ShellContacts(unittest.TestCase):
    def setUp(self):
        self.n, self.k, self.a, self.b = 64, 32, 34, 44
        self.x = jnp.linspace(1., 3., self.n+1)
        q = jnp.tile(jnp.array([1., 0., 1., 0.]), (self.n, 1))
        self.q = q.at[:self.k, 3].set(1.).at[self.a:self.b, 0].set(100.)
        self.gravity = (0., 3.)
        self.cut = .01

    def fits(self, x, q, target=None):
        _, a, b, shock = mesh.shell_bounds(q, .2, self.cut)
        if target is None:
            target = x
        out = propose(x, q, target, a, b, shock, self.cut, self.gravity, by_radius=True)
        inside = propose_inner(x, q, target, out, a, self.cut, self.gravity, outer=b, shocked=shock)
        return inside, out

    def test_follow_sharper_rise_when_first_warm_cell_is_dense(self):
        for density, face in [(9., self.a), (11., self.a-1)]:
            inside, out = self.fits(self.x, self.q.at[self.a-1, 0].set(density))
            self.assertEqual(out.selected(), self.b)
            self.assertEqual(inside.selected(), face)
            self.assertEqual(inside.target[face], self.x[face])
            self.assertEqual(inside.target[self.b], self.x[self.b])

    def test_shocks_and_bad_local_states_release_inner_fit(self):
        a = self.a
        # Two distant samples can indicate pressure balance even with a
        # converging stream or an anomalously dilute first cold cell.
        dip = self.q.at[:, [0, 2]].multiply(10.).at[a-2:a, 0].set(20.)
        dip = dip.at[a, 0].set(1.).at[a, 2].set(.01)
        for q in (self.q.at[a-1, 1].set(4.), self.q.at[a-2, 1].set(-2.),
                  self.q.at[a-1, 2].set(10.), dip):
            inside, out = self.fits(self.x, q)
            self.assertEqual(inside.selected(), -1)
            self.assertEqual(out.selected(), self.b)
            np.testing.assert_array_equal(inside.target, out.target)
        inside, out = self.fits(self.x, self.q.at[self.b+1, 1].set(-3.))
        self.assertEqual(out.selected(), -1)
        self.assertEqual(inside.selected(), a)
        # There must still be room between the band and the shock.
        inside, out = self.fits(self.x, self.q.at[self.b+3:, 0].set(.2))
        self.assertEqual(out.selected(), -1)
        self.assertEqual(inside.selected(), -1)

    def test_preserve_grading_and_release_if_tracer_catches_up(self):
        x, a, b, k = self.x, self.a, self.b, self.k
        target = x.at[k+1].set(x[k]+.001).at[a].add(.02).at[b].add(.015)
        inside, out = self.fits(x, self.q, target)
        self.assertEqual(inside.selected(), a)
        self.assertEqual(out.selected(), b)
        for lo, hi in [(k, a), (a, b)]:
            scale = (x[hi]-x[lo])/(target[hi]-target[lo])
            np.testing.assert_allclose(jnp.diff(inside.target)[lo:hi], scale*jnp.diff(target)[lo:hi])
        squeezed = x.at[k+1].set(x[k]+.04*(x[k+1]-x[k]))
        inside, out = self.fits(squeezed, self.q, x)
        self.assertEqual(inside.selected(), -1)
        self.assertEqual(out.selected(), -1)
        np.testing.assert_array_equal(inside.target, x)
        # Do not displace the tracer anchor, even at a large density jump.
        inside, _ = self.fits(x, self.q.at[k:a, 0].set(100.))
        self.assertEqual(inside.selected(), -1)

    def test_stage_correction_and_swept_volumes_preserve_uniform_gas(self):
        # Uniform gas at rest on a moving grid. Two faces should remain
        # stationary even though their trial positions have moved.
        x, dt = self.x, .002
        q = self.q.at[:, 0].set(1.)
        state, _ = wind.initial_state(x, q[:, :3], self.gravity, 1.2, 0., 0., 0.)
        trial = x+.1*dt*jnp.sin(jnp.pi*(x-1.))
        pair = jnp.array([self.a, self.b])
        gas, _, _, ok, _, xn = hydro_step(state.U, x, trial, dt, self.gravity, None, 0., contacts=pair)
        self.assertTrue(ok)
        np.testing.assert_allclose(xn[pair], x[pair], rtol=0., atol=1.e-14)
        np.testing.assert_allclose(radial.primitives(gas, xn, self.gravity)[:, :3], q[:, :3],
                                   rtol=0., atol=1.e-12)

    def test_selected_faces_transmit_pressure_work(self):
        x, dt = self.x, .002
        q = self.q.at[:, 1].set(.7)
        pair = jnp.array([self.a, self.b])
        state, _ = wind.initial_state(x, q[:, :3], self.gravity, 1.2, 0., 0., 0.)
        mass = state.U[:, 0]
        U = jnp.column_stack((state.U.at[:, 3].set(q[:, 3]*mass), .02*mass))
        trial = x+.708*dt
        _, flux, _, ok, parts, xn = hydro_step(U, x, trial, dt, self.gravity, None, 0., pair,
                                               turbulence=Turbulence(), contacts=pair)
        self.assertTrue(ok)
        self.assertGreater(float(jnp.min(abs(xn[pair]-trial[pair]))), 1.e-6)
        np.testing.assert_allclose(flux[pair][:, [0, 3, 4]], 0., atol=1.e-12)
        np.testing.assert_allclose(flux[pair, 2], parts[:, 0], atol=1.e-12)
        self.assertTrue(np.all(parts[:, 0] > 0.))
        # Integrate the two face velocities independently. The volume
        # change should equal their mean times the trial area and dt.
        area = (4*np.pi/3)*(x*x+x*trial+trial*trial)
        w = (trial-x)/dt
        w1, _ = stage_motion(x, q, w, pair, self.gravity)
        rhs, _, _ = radial.rate(q, x, area, w1, self.gravity, None)
        x1 = jnp.cbrt(x**3+3*dt*area*w1/(4*np.pi))
        q1 = radial.primitives(U[:, :4]+dt*rhs, x1, self.gravity)
        w2, _ = stage_motion(x1, q1, w, pair, self.gravity)
        self.assertGreater(float(jnp.max(abs(w2[pair]-w1[pair]))), 1.e-8)
        volume = (4*np.pi/3)*(xn[pair]**3-x[pair]**3)
        np.testing.assert_allclose(volume, .5*dt*area[pair]*(w1[pair]+w2[pair]), rtol=0., atol=1.e-12)
        # A fast transient supersedes the prediction. Leave ordinary ALE
        # speeds and Riemann fluxes in place at both faces.
        w, shift = stage_motion(x, q, jnp.zeros_like(x), pair, self.gravity)
        np.testing.assert_array_equal(w, 0.)
        np.testing.assert_array_equal(shift, 0.)

    def test_cooling_can_expand_both_edges_with_fitted_contacts(self):
        # The two warm neighbors are already on the dense side. They
        # cross the thermal threshold on an almost isochoric trajectory.
        warm, B = .016, 30.
        q = self.q.at[jnp.array([self.a-1, self.b]), 0].set(1./warm)
        cooling = Cooling.power_law(B, -.5, self.cut)
        state, src = wind.initial_state(self.x, q[:, :3], self.gravity, 1.2, 0., 0., 0.)
        U = state.U.at[:, 3].set(q[:, 3]*state.U[:, 0])
        state = state._replace(U=U, moving=budgets.initial(self.x, U, 0, self.gravity, cooling, .2))
        pair = jnp.array([self.a-1, self.b+1])

        def motion(t, x, q):
            inside, out = self.fits(x, q)
            w = inside.velocity(out.velocity(jnp.zeros_like(x)))
            selected = jnp.stack((inside.selected(), out.selected()))
            return w, jnp.inf, lambda dt: x+dt*w, selected

        np.testing.assert_array_equal(motion(0., self.x, q)[3], pair)
        step = wind.timestepper(motion, src, 0., self.gravity, None, cooling, None, .35, .2, self.n//3)
        times = np.linspace(0., 2.5e-7, 11)
        states = [s for s, _ in wind.integrate(times, state, step, None, [], None, np.inf)]
        crossing = (warm**1.5-(COLD*self.cut)**1.5)*warm/B
        self.assertLess(crossing, times[-1])
        np.testing.assert_array_equal([s.moving.faces[2] for s in states], self.a-(times > crossing))
        np.testing.assert_array_equal([s.moving.faces[3] for s in states], self.b+(times > crossing))
        last = states[-1]
        x = jnp.asarray(last.x)
        q = radial.primitives(jnp.asarray(last.U), x, self.gravity)
        np.testing.assert_array_equal(motion(last.t, x, q)[3], pair)

    def test_active_wind_and_limits(self):
        run = bubble(10., 30., 8., n=128, end=1.6, frames=8, moving_budgets=True,
                     turbulence=True, shell_cells=12, outer_contact=True, inner_contact=True)
        self.assertTrue(run["inner_contact"])
        pin = run["inner_contact_face"]
        self.assertEqual(pin[0], -1)
        on = pin > 0
        self.assertTrue(np.any(on))
        both = on & (run["outer_contact_face"] > 0)
        self.assertTrue(np.any(both))
        self.assertTrue(np.all(run["outer_contact_face"][both] > pin[both]))
        self.assertTrue(np.all(np.isin(run["moving_faces"][on, 2]-pin[on], [0, 1])))
        self.assertTrue(np.all(np.diff(run["edges"], axis=1) > 0.))
        self.assertLess(max(budgets.check_budgets(run).values()), 1.e-10)
        np.testing.assert_array_equal(run["turbulent_power"][run["turbulent_blocked"]], 0.)
        for options in (dict(inner_contact=True), dict(outer_contact=True, inner_contact=-1)):
            with self.assertRaisesRegex(ValueError, "inner_contact"):
                wind.simulate(n=64, turbulence=True, shell_cells=12, **options)

    def test_restrict_stage_fit_to_spherical_single_phase_winds(self):
        from rincewind.clouds import Clouds
        from rincewind.geometry import Flared

        options = dict(n=64, turbulence=True, shell_cells=12, outer_contact=True, inner_contact=True)
        for extra in (dict(clouds=Clouds(1., 1., 1., .01)), dict(geometry=Flared(.04, 1.))):
            with self.assertRaisesRegex(ValueError, "inner_contact"):
                wind.simulate(**options, **extra)
