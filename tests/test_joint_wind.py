"""Clouds, turbulent gas and moving budgets in a variable-area tube."""

from dataclasses import replace
from tempfile import TemporaryDirectory
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from rincewind import budgets, cold_flow, multiphase
from rincewind.checkpoint import claim
from rincewind.clouds import Clouds, Exchange, Sizes
from rincewind.diagnostics import source_balance
from rincewind.geometry import Flared, Fluted, Tabulated
from rincewind.physics import potential
from rincewind.radial import centers, volumes
from rincewind.turbulence import Turbulence
from rincewind.wind import simulate


class JointWind(unittest.TestCase):
    model = Clouds(.002, .3, 1.e-7, .0025, launch_inner=.9)
    tube = Flared(.04, .1)

    def test_swept_volume_and_partial_launch(self):
        x = jnp.array([.01, .038, .048, .08])
        xn = jnp.array([.01, .041, .047, .08])
        gravity = (0., 1.)
        model, tube = self.model, self.tube
        C = multiphase.population(volumes(x, tube), 0., x, gravity, model, geometry=tube)
        step = cold_flow.transport_step(C, x, xn, .001, C*0., gravity,
                                        multiphase.CP*model.temperature, False, geometry=tube)
        self.assertTrue(step.ok)
        np.testing.assert_allclose(step.C[:, 0], volumes(xn, tube), rtol=2.e-14)

        gravity = (1., 1.)
        src = multiphase.source(x, gravity, tube.R, model, geometry=tube)
        a, b = tube.R*model.launch_inner, tube.R*model.launch_outer
        inside = np.clip(x, a, b)
        V = tube.moments(inside[:-1], inside[1:])[0]
        np.testing.assert_allclose(src[:, 0], model.mdot*V/tube.moments(a, b)[0])
        expected = .5*model.velocity**2+multiphase.CP*model.temperature+potential(centers(x, tube), *gravity)
        np.testing.assert_allclose(src[:, 2], expected*src[:, 0])

    def test_launch_intervals_follow_tube_volume(self):
        model, R = self.model, self.tube.R
        edges = np.linspace(model.launch_inner, model.launch_outer, 4)
        annuli = np.column_stack((edges[:-1], edges[1:]))
        for tube in (self.tube, Fluted(R, .3, .05, .002),
                     Tabulated(R, [R, .045, .06], [.02, .007, .03])):
            V = volumes(R*edges, tube)
            split = replace(model, mass=Sizes([model.mass]*3, V/V.sum(), annuli))

            @jax.jit
            def compare(x):
                return tuple(multiphase.source(x, (1., 1.), R, c, geometry=tube)
                             for c in (split, model))

            for face in (np.nextafter(R*edges[1], 0.), .044):
                s, full = compare(jnp.array([.01, .038, face, .050, .08]))
                np.testing.assert_allclose(s.sum(0), full, rtol=1.e-13)
                np.testing.assert_allclose(s[..., 0].sum(1), model.mdot*V/V.sum())
                self.assertEqual(s[0, 2, 0] > 0., face < R*edges[1])

    def test_quiescent_return_and_gross_growth(self):
        x, gravity = jnp.array([.1, .2]), (0., 1.)
        # Columns 4 and 5 hold mass times Mach variance and eddy length.
        U = jnp.array([[1., 0., 1., 0., .04, .1]])
        C = multiphase.population(jnp.array([.5]), 0., x, gravity, self.model, geometry=self.tube)
        for grow, shed in ((1., 0.), (0., 1.), (1., 1.)):
            model = replace(self.model, law=lambda s, m, c: Exchange(grow, shed))
            h, c, tally, peak = multiphase.exchange(U, C, x, .01, gravity, model, None, geometry=self.tube)
            self.assertLess(peak, model.step_fraction)
            if not shed:
                np.testing.assert_allclose(h[:, 4:]/h[:, :1], U[:, 4:]/U[:, :1])
            elif not grow:
                np.testing.assert_array_equal(h[:, 4:], U[:, 4:])
            else:
                # At constant mass the specific scalars decay exponentially.
                np.testing.assert_allclose(h[:, 4:], np.exp(-.01)*U[:, 4:], rtol=1.e-7)
            np.testing.assert_allclose(h[:, :4]-U[:, :4]+(c-C)[:, :4],
                                       [[0., 0., -tally.mix_radiated, 0.]], atol=2.e-16)

    def test_budget_and_restart(self):
        opts = dict(n=32, end=.01, frames=2, rho0=.01, moving_budgets=True,
                    clouds=self.model, turbulence=Turbulence(initial_mach=.15, length_growth=1.),
                    geometry=self.tube)
        with TemporaryDirectory() as path:
            folder = claim(path, **opts)
            run = simulate(checkpoint=folder, **opts)
            # Recompute the final interval starting from the saved middle frame.
            (folder/"00002.npz").rename(folder/"last.npz")
            resumed = simulate(checkpoint=folder, **opts)
        for k in run.keys()-{"advance_seconds", "seconds"}:
            np.testing.assert_array_equal(resumed[k], run[k], err_msg=k)
        self.assertGreater(abs(run["edges"][-1]-run["edges"][0]).max(), 0.)
        self.assertGreater(abs(run["turbulent_power"]).max(), 0.)
        self.assertGreater(run["mix_radiated"][-1], 0.)
        self.assertTrue(np.all(np.diff(run["mix_shell_radiated"], axis=0) >= 0.))
        np.testing.assert_array_equal(run["mix_shell_radiated"].sum(axis=1), run["mix_radiated"])
        np.testing.assert_allclose(run["hot_exchange"][:, 2]+run["cold_exchange"][:, 2], -run["mix_radiated"])
        np.testing.assert_allclose(run["cold_injected"][:, 0], self.model.mdot*run["t"])
        for k in ("hot_residual", "cold_residual", "residual"):
            np.testing.assert_allclose(run[k], 0., atol=1.e-11)
        self.assertGreater(abs(run["launch_hot_exchange"]).max(), 0.)
        np.testing.assert_allclose(source_balance(run)[0], 0., atol=1.e-15)
        self.assertLess(max(budgets.check_budgets(run).values()), 1.e-10)
        contact = budgets.region_budget(run, "contact")
        self.assertGreater(abs(contact["hot_exchange"]).max(), 0.)
        flux = contact["inner"]["energy"]-contact["outer"]["energy"]
        np.testing.assert_allclose(contact["energy"], flux+contact["hot_exchange"][:, 2]-contact["radiated"])

    def test_empty_clouds_preserve_turbulent_wind(self):
        opts = dict(n=16, end=.0002, frames=1, fixed=True, geometry=self.tube,
                    turbulence=Turbulence(initial_mach=.1))
        bare = simulate(**opts)
        empty = simulate(**opts, clouds=replace(self.model, mdot=0.))
        for k in ("U", "turbulent_mach2", "radiated", "outward"):
            np.testing.assert_allclose(empty[k], bare[k], rtol=1.e-12, atol=1.e-16)
        np.testing.assert_array_equal(empty["mix_shell_radiated"], 0.)
