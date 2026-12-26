"""Interactions of the experimental closures with ALE, budgets and restart."""

import argparse
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from rincewind.advance import hydro_step
from rincewind.bubble import bubble
from rincewind.budgets import check_budgets
from rincewind.cli import common_options, run_and_save
from rincewind.radial import centers
from rincewind.refine import refine
from rincewind.turbulence import Turbulence, model_for
from rincewind.wind import initial_state, simulate


class Closures(unittest.TestCase):
    def test_config_and_legacy_parameters(self):
        old = [1.18e-5, 1.2, 1., .102, .3, .02]
        self.assertEqual(model_for(old), Turbulence(initial_mach=.02))
        self.assertEqual(model_for(old).parameters(), tuple(old))
        for field in ("rt_scale", "length_growth", "entrainment"):
            model = Turbulence(**{field: .05})
            self.assertEqual(model_for(list(model.parameters())), model)
            for bad in (-1., np.inf, np.nan):
                with self.assertRaises(ValueError):
                    model_for(model._replace(**{field: bad}))
        for bad in (old+[0.], Turbulence(length_min=0.), Turbulence(length_max=1.1),
                    Turbulence(length_min=.5)):
            with self.assertRaises(ValueError):
                model_for(bad)

    def test_cli(self):
        parser = argparse.ArgumentParser(argument_default=argparse.SUPPRESS)
        common_options(parser)
        with TemporaryDirectory() as folder:
            def parse(text):
                args = vars(parser.parse_args([*text.split(), "--out", str(Path(folder)/"run")]))
                def collect(turbulence, history):
                    return dict(model=turbulence)
                return run_and_save(parser, collect, args)[1]["model"]

            for bad in ("--rt-scale .01", "--turbulence --length-max .1", "--turbulence --entrainment -1"):
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    parse(bad)
            model = parse("--turbulence --length-growth .5 --length-min .01 --rt-scale .02 --entrainment .4")
            self.assertEqual(model, Turbulence(length_growth=.5, length_min=.01, rt_scale=.02, entrainment=.4))

    def test_motion_advects_both_scalars(self):
        x, gravity, dt = np.geomspace(1., 2., 33), (0., 2.), .001
        xn = x+dt*np.sin(np.linspace(0., 2*np.pi, len(x)))
        state, _ = initial_state(x, np.tile([1., 0., 3.], (32, 1)), gravity, 1.2, 0., 0., 0.)
        U = jnp.column_stack((state.U, .04*state.U[:, 0], .01*centers(x)*state.U[:, 0]))
        model = Turbulence(length_growth=1.)
        move = jax.jit(lambda u: hydro_step(u, x, xn, dt, gravity, None, 0., turbulence=model))
        final, flux, _, ok, _ = move(U)
        self.assertTrue(ok)
        self.assertGreater(np.abs(flux[:, 5]).max(), 0.)
        np.testing.assert_allclose(final[:, 4:]-U[:, 4:], -np.diff(flux[:, 4:], axis=0), atol=1.e-16)
        np.testing.assert_allclose(final[:, 4]/final[:, 0], .04, rtol=1.e-14)

    def test_combined_wind(self):
        model = Turbulence(rt_scale=.003, length_growth=.3, entrainment=.4)
        run = simulate(n=96, end=.03, frames=6, turbulence=model, moving_budgets=True)
        self.assertEqual(run["U"].shape, (7, 96, 4))
        self.assertEqual(dict(zip(run["turbulence_names"], run["turbulence_parameters"])), model._asdict())
        for key in ("turbulent_mach2", "turbulent_length_state", "turbulent_power"):
            np.testing.assert_array_equal(run[key][0], 0.)
            self.assertGreater(run[key].max(), 0.)
        for key in ("turbulent_power", "turbulent_heat_cap", "turbulent_entrainment_speed", "turbulent_damkohler"):
            np.testing.assert_array_equal(run[key][run["turbulent_blocked"]], 0.)
        self.assertTrue(np.all(abs(run["turbulent_power"]) <= (1.+1.e-14)*run["turbulent_heat_cap"]))
        self.assertGreater(run["moving_ale"][-1, -1, 7], 0.)
        self.assertLessEqual(run["thermal_peak"].max(), run["thermal_limit"])
        np.testing.assert_allclose(run["residual"], 0., atol=2.e-10)
        self.assertLess(max(check_budgets(run).values()), 1.e-10)

    def test_resume_and_refine_length_state(self):
        model = Turbulence(initial_mach=.02, length_growth=.3)
        with TemporaryDirectory() as folder:
            parent = Path(folder)/"parent"
            options = dict(n=32, end=.04, frames=2, checkpoint=parent, moving_budgets=True)
            coarse = bubble(10., 30., 8., turbulence=model, **options)
            np.testing.assert_allclose(coarse["turbulent_length_state"][0], .02*centers(coarse["edges"][0]))
            with self.assertRaisesRegex(ValueError, "different .*turbulence"):
                bubble(10., 30., 8., turbulence=True, **options)
            last = parent/"00002.npz"
            last.unlink()
            resumed = bubble(10., 30., 8., turbulence=model, **options)
            for key in coarse.keys()-{"seconds", "advance_seconds"}:
                np.testing.assert_array_equal(coarse[key], resumed[key], err_msg=key)
            child = refine(last, n=64, end=.05, frames=1, checkpoint=Path(folder)/"child")
            np.testing.assert_array_equal(child["turbulence_parameters"], coarse["turbulence_parameters"])
            for key in ("turbulent_mach2", "turbulent_length_state"):
                before = coarse["U"][-1, :, 0]*coarse[key][-1]
                after = child["U"][0, :, 0]*child[key][0]
                np.testing.assert_allclose(before, after.reshape(32, 2).sum(axis=1), rtol=1.e-14)
            for key in ("turbulent_outward", "turbulent_length_outward"):
                np.testing.assert_array_equal(child[key][0], coarse[key][-1])
            self.assertGreater(child["steps"][-1], child["steps"][0])
