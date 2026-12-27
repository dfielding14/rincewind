"""Following swept gas as it cools into a dense shell."""

import unittest

import jax.numpy as jnp
import numpy as np

from rincewind import budgets, material_shell, radial, wind
from rincewind.advance import _split_step, hydro_step, wave_limits
from rincewind.bubble import bubble
from rincewind.physics import COLD, GAMMA, Cooling
from rincewind.turbulence import Turbulence


class MaterialShell(unittest.TestCase):
    def setUp(self):
        self.x = jnp.linspace(1., 3., 65)
        self.gravity = (0., 3.)
        self.cooling = Cooling.power_law(3., -.5, .01)
        # Wind ends at face 32, hot compressed gas at 41, swept gas at 54.
        q = jnp.tile(jnp.array([1., .4, 1., 0.]), (64, 1))
        self.q = q.at[:32, 3].set(1.).at[32:54, 0].set(2.).at[35:41, 0].set(8.)

    def motion(self, x, q, t=1., shock=54, **limits):
        return material_shell.motion(t, x, q, jnp.zeros_like(x), 1.25, 1.,
                                     self.cooling, self.gravity, shock, **limits)

    def gas(self, q):
        state, _ = wind.initial_state(self.x, q[:, :3], self.gravity, 1.25, 0., 0., 0.)
        return state.U.at[:, 3].set(q[:, 3]*state.U[:, 0])

    def test_follow_warm_gas_but_leave_space_at_shock(self):
        x, q = self.x, self.q
        w, faces = self.motion(x, q)
        np.testing.assert_array_equal(faces[32:42], 1.)
        np.testing.assert_allclose(w[32:42], .4)
        np.testing.assert_array_equal(faces[50:], 0.)
        np.testing.assert_array_equal(w[x <= 1.25], 0.)
        self.assertEqual(w[-1], 0.)
        # A flat density maximum must clear the shock. A lower shoulder may approach it.
        _, faces = self.motion(x, q.at[37, 0].set(9.), shock=46)
        self.assertEqual(faces[37], 1.)
        np.testing.assert_array_equal(faces[42:], 0.)
        # Release on launch, near the shock, or if the tracer leaves its anchor or retreats too far.
        for w, faces in (self.motion(x, q, t=0.), self.motion(x, q, shock=46),
                         self.motion(x, q.at[32, 3].set(1.)),
                         self.motion(x, q.at[:, 1].set(-1.), start=x[32]-.005, tau=.01)):
            np.testing.assert_array_equal(faces, 0.)
            np.testing.assert_array_equal(w, 0.)

    def test_reject_unresolved_cell_after_batch(self):
        state, _ = wind.initial_state(self.x, self.q[:, :3], self.gravity, 1.25, 0., 0., 0.)
        r = float(self.x[32])
        narrow = r + 9*np.spacing(r)

        def step(s, stop, rows, used):
            x = s.x.at[33].set(narrow)
            return s._replace(t=jnp.minimum(s.t + .125, stop), x=x), rows, used + wind.BATCH

        def run(material):
            return list(wind.integrate([0., 1.], state, step, None, [], None, np.inf, material_shell=material))

        with self.assertRaisesRegex(FloatingPointError, r"t=0\.125.*Cell 32 "):
            run(True)
        self.assertEqual(run(False)[-1][0].t, 1.)

    def test_open_compressed_groups_together(self):
        x, q = self.x, self.q
        w, faces = self.motion(x, q)
        source = 8
        speed, tags = material_shell.recover_spacing(x, q, .4, w, faces, source, self.cooling.cutoff)
        np.testing.assert_array_equal(speed, w)
        np.testing.assert_array_equal(tags, faces)
        for i in (8, 24, 31, 32, 45, 61):
            narrow = x.at[i+1:i+3].set(x[i] + jnp.array([1.e-8, 2.e-8]))
            for bulk in (-2., 0., 2.):
                speed, tags = material_shell.recover_spacing(narrow, q, bulk, w, faces, source, self.cooling.cutoff)
                np.testing.assert_array_equal(tags[i:i+3], 0.)
                far = (np.arange(len(x)) < i) | (np.arange(len(x)) > i+2)
                far[32] = False
                np.testing.assert_array_equal(tags[far], faces[far])
                np.testing.assert_array_equal(speed[:source+1], 0.)
                self.assertEqual(speed[-1], 0.)
                self.assertEqual(speed[32], bulk)
                self.assertTrue(np.all(np.diff(speed[i:i+3]) > 0.))

    def test_gradual_release_only_outside_source(self):
        x, q = self.x, self.q
        w, faces = self.motion(x, q)
        source = 8
        root_eps = np.sqrt(np.finfo(float).eps)
        for i, temperature in ((3, 1.), (39, .001), (39, 1.)):
            # The hot cell reaches the same short crossing time at a larger width.
            gas = q.at[i, 2].set(temperature*q[i, 0])
            scale = max(1., np.sqrt(temperature/self.cooling.cutoff))
            narrow = x.at[i].set(x[i+1]*(1. - 1.5*root_eps*scale))
            speed, tags = material_shell.recover_spacing(narrow, gas, -.4, w, faces, source, self.cooling.cutoff)
            if i < source:
                np.testing.assert_array_equal(speed, w)
                np.testing.assert_array_equal(tags, faces)
            else:
                np.testing.assert_allclose(tags[i:i+2], .5, atol=1.e-8)
                # One isolated cell opens about its moving midpoint.
                self.assertGreater(speed[i+1]-speed[i], w[i+1]-w[i])
                self.assertAlmostEqual(float(speed[i+1]+speed[i]), float(w[i+1]+w[i]))
                far = (np.arange(len(x)) < i) | (np.arange(len(x)) > i+1)
                np.testing.assert_array_equal(speed[far], w[far])
                np.testing.assert_array_equal(tags[far], faces[far])

    def test_leave_room_for_the_tracer_stage_correction(self):
        tau = .02
        x, q = self.x, self.q
        start = x[32]-.005
        w, faces = self.motion(x, q, start=start, tau=tau)
        limit = .25*jnp.sqrt(GAMMA*q[32, 2]/q[32, 0])
        d = np.sqrt(np.finfo(float).eps)*x[54]*np.sqrt(q[53, 2]/(q[53, 0]*self.cooling.cutoff))
        # Two neighbors share their smaller release. Their extra
        # opening must leave the fully released cell expanding.
        for ratio in (1.5, .9):
            narrow = x.at[53].set(x[54]-ratio*d).at[52].set(x[54]-(ratio+.8)*d)
            speed, fit = material_shell.recover_spacing(narrow, q, -.25, w, faces, 8, self.cooling.cutoff)
            self.assertGreaterEqual(x[32]+tau*(speed[32]-limit*fit[32]), start)
            self.assertGreater(speed[53], speed[52])
            self.assertAlmostEqual(float(fit[32]), max(0., ratio-1.))

    def test_both_stages_keep_the_opening_and_a_distant_fit(self):
        w, faces = self.motion(self.x, self.q)
        x = self.x.at[39].set(self.x[38]+1.e-8)
        w, faces = material_shell.recover_spacing(x, self.q, .4, w, faces, 8, self.cooling.cutoff)
        state, _ = wind.initial_state(x, self.q[:, :3], self.gravity, 1.25, 0., 0., 0.)
        dt = wave_limits(self.q, x, w, .35).min()
        trial = x+dt*w
        _, flux, _, ok, _, edges = hydro_step(state.U, x, trial, dt, self.gravity, None, 0., contacts=faces)
        self.assertTrue(ok)
        np.testing.assert_array_equal(edges[38:40], trial[38:40])
        self.assertGreater(edges[39]-edges[38], x[39]-x[38])
        self.assertAlmostEqual(float(flux[33, 0]/dt), 0., places=12)

    def test_stage_fit_fades_continuously_when_a_cell_narrows(self):
        w, faces = self.motion(self.x, self.q)
        q = self.q.at[:, 1].add(.01)
        root_eps = np.sqrt(np.finfo(float).eps)
        d = root_eps*self.x[39]*np.sqrt(q[38, 2]/(q[38, 0]*self.cooling.cutoff))
        for ratio in (2.001, 1.999, 1.5, .99):
            x = self.x.at[38].set(self.x[39]-ratio*d)
            trial, weight = material_shell.recover_spacing(x, self.q, .4, w, faces, 8, self.cooling.cutoff)
            velocity, _ = material_shell.stage_motion(x, q, trial, weight, self.gravity)
            fraction = np.clip(ratio-1., 0., 1.)
            self.assertAlmostEqual(float(velocity[38]), float(trial[38]+fraction*(.41-trial[38])))
            self.assertAlmostEqual(float(velocity[32]), .41)
            self.assertAlmostEqual(float(velocity[33]), .41)

    def test_release_local_compressions_and_reopen_a_narrow_cell(self):
        for q in (self.q.at[38:, 1].set(-1.), self.q.at[38:, 2].set(3.)):
            _, faces = self.motion(self.x, q)
            self.assertEqual(faces[38], 0.)
        for i in (31, 32, 37, 44):
            x = self.x.at[i+1].set(self.x[i]+1.e-5)
            w, faces = self.motion(x, self.q)
            np.testing.assert_array_equal(faces[i:i+2], 0.)
            self.assertGreater(w[i+1], w[i])
            self.assertEqual(faces[41], 1.)
            # Protect narrow cells after the entire layer loses its fit.
            w, faces = self.motion(x, self.q, shock=46)
            np.testing.assert_array_equal(faces, 0.)
            self.assertGreater(w[i+1], w[i])

    def test_material_faces_pass_pressure_work_and_preserve_scalars(self):
        x, dt = self.x, .001
        w, faces = self.motion(x, self.q)
        probe = jnp.arange(32, 42)
        U = self.gas(self.q)
        U = jnp.column_stack((U, .01*U[:, 0], .02*U[:, 0]))
        # Deliberately miss the gas speed in the mesh prediction.
        trial = x+dt*(w+.01*faces)
        gas, flux, _, ok, parts, edges = hydro_step(
            U, x, trial, dt, self.gravity, None, 0., probe,
            contacts=faces, turbulence=Turbulence(length_growth=1.))
        self.assertTrue(ok)
        self.assertTrue(np.all(edges[probe] < trial[probe]))
        carried = [0, 3, 4, 5]  # Mass, wind mass, turbulence variance and length.
        np.testing.assert_allclose(flux[probe][:, carried], 0., atol=1.e-12)
        np.testing.assert_allclose(gas[32:41, carried], U[32:41, carried], rtol=0., atol=1.e-12)
        self.assertTrue(np.all(parts[:, 0] > 0.))
        np.testing.assert_allclose(flux[probe, 2], parts[:, 0], rtol=0., atol=1.e-12)

    def test_a_material_cell_can_cross_the_cold_threshold(self):
        # In the uniform interior d(T**1.5)/dt = -3*rho for this cooling law.
        warm, cold = .016, .99*COLD*self.cooling.cutoff
        q = self.q.at[:, 1].set(0.).at[35:41, 0].set(1./warm)
        dt = (warm**1.5-cold**1.5)*warm/3.
        w, faces = self.motion(self.x, q)
        np.testing.assert_array_equal(faces[37:39], 1.)
        gas, _, _, loss, _, _, ok, _, _, edges = _split_step(
            self.gas(q), self.x, self.x+dt*w, dt, 0., self.cooling, None,
            self.gravity, None, None, contacts=faces)
        self.assertTrue(ok)
        self.assertGreater(loss[37], 0.)
        rho, _, p, _ = radial.primitives(gas, edges, self.gravity)[37]
        self.assertAlmostEqual(float(p/rho), cold, places=12)

    def test_avoid_spurious_radiation_at_a_cold_contact(self):
        # At rest and at the cutoff the shell cannot cool any further.
        # An ordinary moving face sweeps hot gas into a cold cell.
        x, dt = self.x, 1.e-5
        q = self.q.at[:, 1].set(0.).at[35:41, 0].set(1./self.cooling.cutoff)
        _, faces = self.motion(x, q, t=0.)
        trial = x.at[35].add(-.02*dt).at[41].add(.02*dt)

        def radiated(selected):
            _, _, _, loss, _, _, ok, *_ = _split_step(
                self.gas(q), x, trial, dt, 0., self.cooling, None,
                self.gravity, None, None, contacts=selected)
            self.assertTrue(ok)
            return loss

        ordinary, material = radiated(None), radiated(faces)
        np.testing.assert_allclose(material[35:41], 0., atol=1.e-12)
        self.assertGreater(float((ordinary-material).sum()), 1.e-6)

    def test_wind_and_option_limits(self):
        options = dict(n=128, turbulence=True, shell_cells=12, material_shell=True)
        run = bubble(10., 30., 8., end=1.2, frames=6, moving_budgets=True, **options)
        self.assertTrue(run["material_shell"])
        mask = run["material_shell_faces"]
        self.assertEqual(mask.dtype, bool)
        self.assertEqual(mask.shape, run["edges"].shape)
        self.assertFalse(mask[0].any())
        self.assertTrue(mask[:, 64].any())
        self.assertTrue(np.all(np.diff(run["edges"]) > 0.))
        self.assertLess(max(budgets.check_budgets(run).values()), 1.e-10)
        for change in (dict(material_shell=1), dict(outer_contact=True), dict(inner_contact=True),
                       dict(shell_cells=3), dict(conductivity=.01), dict(inflow_cells=1), dict(turbulence=False)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                wind.simulate(**(options | change))

    def test_restrict_material_motion_to_spherical_single_phase_winds(self):
        from rincewind.clouds import Clouds
        from rincewind.geometry import Flared

        options = dict(n=64, turbulence=True, shell_cells=12, material_shell=True)
        for extra in (dict(clouds=Clouds(1., 1., 1., .01)), dict(geometry=Flared(.04, 1.))):
            with self.assertRaisesRegex(ValueError, "material_shell"):
                wind.simulate(**options, **extra)
