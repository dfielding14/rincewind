"""Verify boundary selection, transfer signs and independent regional closure."""
import unittest

import jax.numpy as jnp
import numpy as np

from rincewind import budgets
from rincewind.physics import Cooling, GAMMA
from rincewind.radial import volumes
from rincewind.wind import initial_state, simulate


class MovingBudgets(unittest.TestCase):
    def test_selection(self):
        # Two source cells, free wind, shocked wind, cold wind and swept ambient gas.
        x = jnp.arange(1., 10.)
        q = jnp.array([[1., 1., 3., 1.]]*2 + [[1., 4., 1., 1.]] + [[2., .1, 4., .9]]*2
                      + [[10., 0., .9, .7], [14., 0., 1., .1], [1., -1., .5, 0.]])
        curve = Cooling.power_law(1., 0., .1)
        idx, fed = budgets.locate(x, q, 2, curve, 1.)
        np.testing.assert_array_equal(idx, [2, 3, 5, 7, 6])
        self.assertTrue(fed)
        # The tracer can survive the disappearance of a cold shell.
        idx, fed = budgets.locate(x, q.at[:, 2].set(4.), 2, curve, 1.)
        np.testing.assert_array_equal(idx, [2, 2, 2, 2, 6])
        self.assertFalse(fed)

    def test_moving_cut_in_static_gas(self):
        x = jnp.arange(1., 7.)
        vol = volumes(x)
        mass = 2*vol
        U = jnp.column_stack((mass, 0*mass, 3*vol/(GAMMA-1), .4*mass))
        old, new = jnp.array([1, 4, 3]), jnp.array([4, 1, 3])
        m, wind, energy, work, kin, phi = budgets.reclassify(old, new, x, U, (0., 6.)).T
        dv = np.array([1., -1., 0.])*vol[1:4].sum()
        np.testing.assert_allclose(m, -2*dv)
        np.testing.assert_allclose(wind, .4*m)
        np.testing.assert_allclose(work, 3*dv)
        np.testing.assert_allclose(energy-work, -3*GAMMA/(GAMMA-1)*dv)
        np.testing.assert_array_equal(kin, 0.)
        np.testing.assert_array_equal(phi, 0.)

    def test_shell_birth_and_death(self):
        x = jnp.arange(1., 8.)
        gravity = (1., 7.)
        cooling = Cooling.power_law(1., 0., .1)
        q = jnp.tile(jnp.array([1., 0., 1.]), (6, 1))
        q = q.at[4].set(jnp.array([10., 0., 1.]))
        state, _ = initial_state(x, q, gravity, 2., 0., 0., 0.)
        U = state.U.at[:4, 3].set(state.U[:4, 0])
        # Change the reference alone to isolate reclassification at fixed U.
        init = budgets.initial(x, U, 1, gravity, cooling, 10.)
        def change(old, ref):
            return budgets.advance(old, x, U, state.rad, jnp.zeros_like(old.ale),
                                   1, gravity, cooling, ref)
        formed = change(init, 1.)
        lost = change(formed, 10.)
        np.testing.assert_array_equal(formed.faces, [1, 1, 4, 5, 4])
        np.testing.assert_array_equal(lost.faces, init.faces)
        np.testing.assert_array_equal(lost.resets, [2, 2, 0])
        np.testing.assert_allclose(lost.sweep, 0., atol=1.e-12)
        history = [budgets.snapshot(b, np.array(x), np.array(U), *gravity) for b in (init, formed, lost)]
        run = dict(t=np.arange(3.), injection=[1., 0., 1.], launch_flux=np.zeros((3, 4)))
        run.update({k: np.array([row[k] for row in history]) for k in history[0]})
        self.assertLess(max(budgets.check_budgets(run).values()), 1.e-10)
        shell = budgets.region_budget(run, "shell")
        np.testing.assert_array_equal(shell['persistent'], False)
        np.testing.assert_allclose(shell['mass'], np.array([1, -1])*U[4, 0])
        run["moving_ale"][1, 3, 7] += .25
        self.assertAlmostEqual(budgets.check_budgets(run)['shell_energy'], .125)

    def test_no_wind(self):
        with self.assertRaisesRegex(ValueError, "powered wind"):
            simulate(mdot=0., pdot=0., power=0., moving_budgets=True)

    def test_subcycled_hot_bubble(self):
        # A hot bubble between a supersonic free wind and a cold ambient shell.
        # The inner cut at 20 coincides with the left reflux face.
        from rincewind.advance import timestepper
        from rincewind.physics import Transport

        x = jnp.linspace(1., 2., 65)
        gravity = (1., 2.)
        cooling = Cooling.power_law(1.e-3, 0., .1)
        q = jnp.tile(jnp.array([1., .01, 1.]), (64, 1))
        q = q.at[:20, 1].set(3.).at[34:38].set(jnp.array([8., .01, .8]))
        state, src = initial_state(x, q, gravity, x[4], .01, 0., .1)
        U = state.U.at[:34, 3].set(state.U[:34, 0])
        state = state._replace(U=U, moving=budgets.initial(x, U, 4, gravity, cooling, 1.),
                               budgets=jnp.zeros((2, 4)), caps=state.caps.at[31].set(1.e-6))
        np.testing.assert_array_equal(state.moving.faces, [4, 20, 34, 38, 34])

        def motion(t, x, q):
            velocity = jnp.zeros_like(x).at[5:-1].set(.03)
            return velocity, jnp.inf, lambda dt: x+velocity*dt

        step = timestepper(motion, src, 1., gravity, None, cooling, Transport(diffusivity=.01),
                           .35, 1., 18)
        new, _, _ = step(state, 8.e-6, None, 0)
        self.assertGreater(new.substeps, 1)
        rows = [budgets.snapshot(s.moving, np.array(s.x), np.array(s.U), *gravity) for s in (state, new)]
        run = {k: np.array([row[k] for row in rows]) for k in rows[0]}
        run.update(t=np.array([0., new.t]), launch_flux=np.array([state.budgets[1], new.budgets[1]]),
                   injection=[.01, 0., .1])
        hot = budgets.region_budget(run, "hot")
        self.assertTrue(hot["persistent"][0] and hot["fed"][0])
        self.assertGreater(hot["outer"]["work"][0], 0.)
        self.assertGreater(hot["outer"]["heat"][0], 0.)
        self.assertGreater(hot["radiated"][0], 0.)
        self.assertLess(max(budgets.check_budgets(run).values()), 1.e-6)
        np.testing.assert_allclose(hot["retention_proxy"]*.1*new.t,
                                   hot["thermal"]+hot["outer"]["work"], atol=1.e-13)
