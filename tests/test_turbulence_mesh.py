"""Cold shell refinement with no prescribed or Spitzer conductivity."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from rincewind import mesh
from rincewind.advance import turbulent_step
from rincewind.bubble import bubble
from rincewind.budgets import check_budgets
from rincewind.physics import Cooling
from rincewind.shock import find_shock
from rincewind.turbulence import Turbulence
from rincewind.wind import initial_state, simulate


class TurbulentMesh(unittest.TestCase):
    def test_cooling_flow_has_resolved_shell_and_insulated_upstream(self):
        run = bubble(10., 30., 8., n=128, end=1.6, frames=8, turbulence=True,
                     shell_cells=12, moving_budgets=True)
        self.assertEqual(run["shell_cells"], 12)
        self.assertEqual(run["conductivity"], 0.)
        self.assertEqual(run["diffusivity"], 0.)
        self.assertEqual(run["spitzer"], 0.)
        inner, outer, contact = run["moving_faces"][-1, 2:]
        self.assertGreaterEqual(outer-inner, 4)
        self.assertLessEqual(abs(inner-contact), 3)
        self.assertGreater(run["moving_ale"][-1, -1, 7], 0.)
        self.assertLess(max(check_budgets(run).values()), 1.e-10)
        cooling = Cooling(*run["cooling"].T)
        locate = jax.jit(jax.vmap(lambda x, q: find_shock(x, q, 1., cooling).radius))
        front = np.asarray(locate(run["edges"], run["q"]))
        upstream = run["edges"] >= front[:, None]
        self.assertTrue(upstream[-1].any())
        np.testing.assert_array_equal(run["turbulent_power"][upstream], 0.)

    def test_shell_mass_at_the_cutoff(self):
        # Thin shell at pressure P and density P/cut. Extra cells are ignored.
        x = np.array([1., 2., 2.01, 2.02, 3.])
        rho = np.array([1000., 100., 100., 1000.])
        select = np.array([False, True, True, False])
        width = mesh.shell_thickness(x, rho, select, 2.01, pressure=1., cut=.01)
        np.testing.assert_allclose(width, (2.02**3-2.**3)/(3*2.01**2), rtol=1.e-13)
        doubled_pressure = mesh.shell_thickness(x, rho, select, 2.01, pressure=2., cut=.01)
        self.assertAlmostEqual(float(width), 2*float(doubled_pressure))

    def test_refine_around_tracer_without_adding_heat(self):
        n, k = 64, 32
        source = jnp.linspace(.1, 1., 5)
        x = mesh.graded(source, 2., 5., n)
        # A thin, isobaric band next to the tracer. Physical conduction is
        # absent and there is no shock pair to enable the turbulent channel.
        q = jnp.tile(jnp.array([1., 0., 1., 0.]), (n, 1))
        q = q.at[:k, 3].set(1.).at[k+1:k+3, 0].set(100.)
        args = (x, 1., Cooling.power_law(1., 0., .01), None, 1., 0., 16.)
        base = mesh.redistribute(*args)
        refine = mesh.redistribute(*args, shell_target=12.)

        @jax.jit
        def advance(q):
            def take(motion):
                _, tau, move = motion(1., x, q)
                return move(.1*tau)
            return take(base), take(refine)

        old, new = advance(q)
        np.testing.assert_array_equal(new[:5], source)
        np.testing.assert_array_equal(old[k], new[k])
        np.testing.assert_array_equal(old[-1], new[-1])
        self.assertTrue(np.all(np.diff(new) > 0.))
        self.assertLess(new[k+1]-new[k], old[k+1]-old[k])
        self.assertLess(new[k]-new[k-1], old[k]-old[k-1])
        # With no compression the refinement must recover ordinary grading.
        old, unrefined = advance(q.at[:, 0].set(1.))
        np.testing.assert_allclose(old, unrefined, rtol=1.e-15)

        gravity = (0., 5.)
        state, _ = initial_state(new, q[:, :3], gravity, 1., 0., 0., 0.)
        mass = state.U[:, 0]
        U = jnp.column_stack((state.U.at[:, 3].set(mass*q[:, 3]), mass*.01))
        final, _, heat = turbulent_step(U, new, 1.e-6, gravity, Turbulence())
        np.testing.assert_array_equal(final[:, :4], U[:, :4])
        np.testing.assert_array_equal(heat, 0.)

    def test_invalid_mesh_options(self):
        options = dict(n=32, turbulence=True, shell_cells=8)
        for extra in (dict(fixed=True), dict(turbulence=False), dict(cooling=None), dict(field_cells=1),
                      dict(shell_cells=-1), dict(shell_cells=17), dict(mdot=0., pdot=0., power=0.)):
            with self.assertRaisesRegex(ValueError, "shell_cells"):
                simulate(**(options | extra))
