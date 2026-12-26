"""Cloud feedback, exchange accuracy, and global budgets on real wind grids."""

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from rincewind.bubble import bubble, compare
from rincewind.clouds import Clouds, rates
from rincewind.multiphase import CP, exchange, population
from rincewind.physics import GAMMA, Cooling, potential
from rincewind.radial import centers, primitives, volumes
from rincewind.wind import simulate


class CloudExchange(unittest.TestCase):
    gravity = (1., 10.)
    model = Clouds(0., 0., .005, .02)
    cooling = Cooling.power_law(.2, 0., .02)

    def setUp(self):
        self.x = jnp.array([1., 1.1])
        self.phi = float(potential(centers(self.x), *self.gravity)[0])
        volume = volumes(self.x)
        self.U = volume[:, None]*jnp.array([1., .2, .5*.2**2 + .2/(GAMMA-1) + self.phi, .8])
        self.C = population(.15*volume, .5, self.x, self.gravity, self.model)

    def check_pair(self, h, c, radiated):
        delta = (h-self.U + (c-self.C)[:, :4]).sum(0)
        np.testing.assert_allclose(delta, [0., 0., -radiated, 0.], atol=8.e-15)
        m, p, e, _, _ = c.T
        np.testing.assert_allclose(e, .5*p*p/m + (self.phi+CP*self.model.temperature)*m, rtol=1.e-14)

    def test_journal_energy_transfer_and_loss(self):
        q = primitives(self.U, self.x, self.gravity)
        G, L, D = (float(v[0]) for v in rates(q, self.C, self.model, self.cooling)[:3])
        bh = CP*.2 + .5*.2**2 + self.phi
        bc = CP*.02 + .5*.5**2 + self.phi
        expected = [L-G, L*.5-G*.2-D, L*bc-G*bh-D*.5, -.8*G]
        dt = 1.e-8
        h, c, tally, _ = exchange(self.U, self.C, self.x, dt, self.gravity, self.model, self.cooling)
        np.testing.assert_allclose(tally.hot_exchange/dt, expected, rtol=3.e-7)
        np.testing.assert_allclose(tally.mix_radiated/dt, G*(CP*.18 + .5*.3**2), rtol=3.e-7)
        self.check_pair(h, c, tally.mix_radiated)

    def test_second_order_exchange(self):
        step = jax.jit(lambda h, c, dt: exchange(h, c, self.x, dt, self.gravity, self.model, self.cooling))
        results = []
        for n in (4, 8, 16):
            h, c, rad = self.U, self.C, 0.
            for _ in range(n):
                h, c, tally, fraction = step(h, c, .05/n)
                self.assertLess(float(fraction), self.model.step_fraction)
                rad += tally.mix_radiated
            self.check_pair(h, c, rad)
            results.append(np.asarray(h))
        ratio = np.linalg.norm(results[0]-results[1])/np.linalg.norm(results[1]-results[2])
        self.assertAlmostEqual(ratio, 4., delta=.35)

    def test_drag_heats_diffuse_gas(self):
        drag = replace(self.model, f_turb=0.)
        h, c, tally, _ = exchange(self.U, self.C, self.x, .1, self.gravity, drag, None)
        self.assertEqual(tally.mix_radiated, 0.)
        self.assertLess(tally.drag_impulse, 0.)
        self.assertGreater(primitives(h, self.x, self.gravity)[0, 2], .2)
        self.check_pair(h, c, 0.)

    def test_dissolution_returns_entire_remnant(self):
        # Pure shedding just above the destruction threshold.
        c0 = self.C.at[:, 4].multiply(99.9).at[:, 3].set(.1*self.C[:, 0])
        h, c, tally, peak = exchange(self.U, c0, self.x, .002, self.gravity,
                                     replace(self.model, c_drag=0.), None)
        self.assertLess(peak, self.model.step_fraction)
        np.testing.assert_array_equal(c, 0.)
        np.testing.assert_allclose(h, self.U+c0[:, :4], rtol=2.e-15)
        np.testing.assert_allclose(tally.cloud_shed+tally.cloud_dissolved, c0[0, 0])
        self.assertEqual(tally.cloud_destroyed, c0[0, 4])


class MultiphaseWind(unittest.TestCase):
    model = Clouds(.002, .3, 1.e-7, .0025)

    def test_wind_source_and_feedback(self):
        run = simulate(rho0=.01, n=32, end=.006, frames=2, clouds=self.model)
        self.assertFalse(run["subcycle_enabled"])
        for key in ("cloud_grown", "cloud_shed", "mix_radiated", "cold_merged"):
            self.assertGreater(run[key][-1], 0.)
        self.assertGreater(run["cold_U"][-1, :, 3].sum(), 0.)
        self.assertLessEqual(run["exchange_peak"].max(), self.model.step_fraction)
        self.assertGreater(abs(run["edges"][-1]-run["edges"][0]).max(), 0.)
        np.testing.assert_allclose(run["cold_injected"][:, 0], self.model.mdot*run["t"])
        for key in ("residual", "hot_residual", "cold_residual"):
            np.testing.assert_allclose(run[key], 0., atol=1.e-11)
        np.testing.assert_array_equal(run["cold_gravity_error"], 0.)

    def test_empty_population_reduces_to_single_level_wind(self):
        opts = dict(n=16, end=1.e-4, frames=1, fixed=True, subcycle_enabled=False)
        baseline = simulate(**opts)
        empty = simulate(**opts, clouds=replace(self.model, mdot=0.))
        np.testing.assert_array_equal(empty["cold_U"], 0.)
        np.testing.assert_allclose(empty["U"], baseline["U"], rtol=3.e-14, atol=1.e-15)

    def test_seeded_clouds_fall_into_sink(self):
        def profile(r):
            return np.column_stack((.001*(r < 1.), np.full_like(r, -.1)))

        run = bubble(.1, 1., 5., n=16, frames=1, end=.0005, fixed=True,
                     clouds=Clouds(.001, .3, 1.e-5, .01), cold_profile=profile)
        self.assertGreater(run["cold_outward"][-1, 0], 0.)
        self.assertLess(run["cold_force"][-1], 0.)
        self.assertGreater(run["mix_radiated"][-1], 0.)
        np.testing.assert_allclose(run["residual"], 0., atol=2.e-12)
        np.testing.assert_allclose(run["cold_residual"], 0., atol=2.e-12)

    def test_unsupported_options(self):
        with self.assertRaisesRegex(ValueError, "cold_profile"):
            simulate(cold_profile=lambda r: r)
        with self.assertRaisesRegex(ValueError, "annulus"):
            simulate(clouds=self.model, rout=.045)
        with self.assertRaisesRegex(ValueError, "parcel"):
            simulate(clouds=self.model, parcel_edges=[0., 1.])
        with TemporaryDirectory() as name:
            folder = Path(name)/"invalid"
            with self.assertRaisesRegex(ValueError, "cold_profile"):
                bubble(.1, 1., 5., clouds=self.model, checkpoint=folder, cold_profile=lambda r: r)
            self.assertFalse(folder.exists())

    def test_single_fluid_diagnostics_reject_clouds(self):
        from study.analyze import analyze

        coupled = dict(cold_U=np.zeros((2, 16, 5)), energy=0.)
        for wind, control in ((coupled, {}), ({}, coupled)):
            with self.assertRaisesRegex(ValueError, "multiphase"):
                compare(wind, control)
        with TemporaryDirectory() as folder:
            np.savez(Path(folder)/"coupled.npz", **coupled)
            result = analyze(Path(folder))
            self.assertFalse(result["runs"])
            self.assertIn("multiphase", result["skipped"]["coupled.npz"])

    def test_cloud_command_options(self):
        from rincewind.cli import common_options, run_and_save

        parser = argparse.ArgumentParser(argument_default=argparse.SUPPRESS)
        common_options(parser)
        with TemporaryDirectory() as folder:
            args = ["--out", str(Path(folder)/"result"), "--cloud-areas", "0", "2"]
            with patch.object(parser, "error", side_effect=ValueError), self.assertRaises(ValueError):
                run_and_save(parser, None, vars(parser.parse_args(args)))
            args += ["--clouds", ".002", ".3", "1e-7", ".0025"]

            def solve(clouds, history):
                self.assertEqual(clouds, replace(self.model, f_cool=0.))
                return dict(mdot=clouds.mdot)

            path, _ = run_and_save(parser, solve, vars(parser.parse_args(args)))
            self.assertTrue(path.is_file())

    def test_resume_partial_and_extend_on_same_grid(self):
        from rincewind.checkpoint import save
        from rincewind.refine import refine

        def interrupt(folder, i, stop, state, seconds, crossings):
            save(folder, i, stop, state, seconds, crossings)
            if i == 2 and .01 < state.t < stop:
                raise KeyboardInterrupt

        model = Clouds(.001, .3, 1.e-5, .01)
        options = dict(sonic=.1, energy=50., speed=5., n=16, clouds=model)
        whole = bubble(**options, end=.03, frames=3)
        self.assertGreater(whole["mix_radiated"][-1], 0.)
        with TemporaryDirectory() as name:
            folder, child = Path(name)/"parent", Path(name)/"child"
            with patch.multiple("rincewind.wind", BATCH=1, save=interrupt), self.assertRaises(KeyboardInterrupt):
                bubble(**options, end=.02, frames=2, checkpoint=folder, checkpoint_minutes=0.)
            run = bubble(**options, end=.03, frames=3, checkpoint=folder)
            for key in whole.keys() - {"seconds", "advance_seconds"}:
                np.testing.assert_array_equal(run[key], whole[key], err_msg=key)
            with self.assertRaisesRegex(ValueError, "different clouds"):
                bubble(**dict(options, clouds=replace(model, c_drag=0.)),
                       end=.03, frames=3, checkpoint=folder)
            with self.assertRaisesRegex(ValueError, "original grid"):
                refine(folder/"00002.npz", n=32, checkpoint=child, end=.04, frames=2)
            self.assertFalse(child.exists())
