"""Coupling to ALE mass fluxes, moving budgets, and the original heat channels."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from rincewind.advance import _split_step, hydro_step
from rincewind.budgets import check_budgets
from rincewind.physics import Transport
from rincewind.turbulence import Turbulence, model_for
from rincewind.wind import initial_state, simulate


class TurbulentWind(unittest.TestCase):
    def test_options(self):
        self.assertIsNone(model_for(False))
        self.assertIsNone(model_for(None))
        self.assertEqual(model_for(True), Turbulence())
        self.assertEqual(model_for(list(Turbulence())), Turbulence())  # JSON checkpoint options
        for opt in (1., Turbulence(seed=-1.), Turbulence(growth=np.nan), Turbulence(mixing=np.inf),
                    Turbulence(max_mach=0.), Turbulence(initial_mach=.9)):
            with self.assertRaises(ValueError):
                simulate(turbulence=opt)
        for opt in (dict(diffusivity=1.), dict(precursor_cells=1), dict(field_cells=1)):
            with self.assertRaises(ValueError):
                simulate(turbulence=True, **opt)

    def test_scalar_follows_ale_mass_flux(self):
        x = np.geomspace(1., 2., 33)
        gravity = (0., 2.)
        q = np.tile([1., 0., 3.], (32, 1))
        state, _ = initial_state(x, q, gravity, 1.2, 0., 0., 0.)
        dt = .001
        xn = x + dt*np.sin(np.linspace(0., 2*np.pi, len(x)))

        @jax.jit
        def move(U):
            return hydro_step(U, x, xn, dt, gravity, None, 0., turbulence=Turbulence())

        for X in (np.full(32, .03), np.linspace(.02, .05, 32)):
            U = jnp.column_stack((state.U, X*state.U[:, 0]))
            final, F, _, ok, _ = move(U)
            self.assertTrue(ok)
            self.assertGreater(np.abs(F[:, 4]).max(), 0.)
            np.testing.assert_allclose(final[:, 4]-U[:, 4], -np.diff(F[:, 4]), atol=1.e-16)
            new = np.asarray(final[:, 4]/final[:, 0])
            self.assertGreaterEqual(new.min(), X.min()-1.e-15)
            self.assertLessEqual(new.max(), X.max()+1.e-15)

    def test_physical_conduction_still_crosses_shocks(self):
        x = jnp.linspace(1., 2., 65)
        gravity = (0., 2.)
        q = np.repeat([[.25, 5., .6], [.75, 1., 6.6], [3., 1., 6.6], [1., -1., .6]], 16, axis=0)
        state, _ = initial_state(x, q, gravity, 1.2, 0., 0., 0.)
        U = jnp.column_stack((state.U, .01*state.U[:, 0]))
        U = U.at[:32, 3].set(U[:32, 0])
        micro = Transport(conductivity=1.e-5, spitzer=1.e-6, saturation=.3)

        @jax.jit
        def probe(mixing):
            model = Turbulence(seed=0., growth=0., decay=0., mixing=mixing)
            step = _split_step(U, x, x, 1.e-5, 0., None, micro, gravity, None,
                               jnp.array([16, 32, 48]), model)
            return step[-1][:, 7]

        base, mixed = np.asarray(probe(0.)), np.asarray(probe(1.e8))
        self.assertLess(base[0], 0.)
        self.assertGreater(base[2], 0.)
        # The shocks are many diffusion lengths from the contact in this step.
        np.testing.assert_allclose(mixed[[0, 2]], base[[0, 2]], rtol=1.e-9)
        self.assertGreater(mixed[1], base[1])

    def test_wind_self_starts_and_closes_moving_budgets(self):
        a = simulate(n=96, end=.03, frames=6, turbulence=True, moving_budgets=True)
        self.assertEqual(a["U"].shape, (7, 96, 4))
        self.assertFalse(a["subcycle_enabled"])
        self.assertFalse(a["substeps"].any())
        np.testing.assert_array_equal(a["turbulent_mach2"][0], 0.)
        self.assertGreater(a["turbulent_mach2"].max(), 0.)
        self.assertLessEqual(a["turbulent_mach2"].max(), Turbulence().max_mach**2)
        self.assertTrue(a["turbulent_blocked"][0].all())
        np.testing.assert_array_equal(a["turbulent_power"][a["turbulent_blocked"]], 0.)
        self.assertGreater(a["moving_ale"][-1, -1, 7], 0.)
        self.assertLessEqual(a["thermal_peak"].max(), a["thermal_limit"])
        np.testing.assert_allclose(a["residual"], 0., atol=2.e-10)
        self.assertLess(max(check_budgets(a).values()), 1.e-10)
