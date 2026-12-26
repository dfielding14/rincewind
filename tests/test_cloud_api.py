"""Alternative and user-defined exchange laws share a single conservative step."""

import argparse
from dataclasses import dataclass, replace
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from rincewind.bubble import bubble
from rincewind.checkpoint import claim
from rincewind.cli import common_options, run_and_save
from rincewind.cloud_laws import Dutta25, NG24Loss
from rincewind.clouds import Clouds, Counts, Exchange, coupled_rates, fb22, rates
from rincewind.multiphase import CP, exchange, population
from rincewind.physics import GAMMA, Cooling
from rincewind.population import BreakupCoagulation
from rincewind.radial import centers, volumes
from rincewind.wind import simulate


def recycling(s, model, cooling):
    """Equal gross rates with a linear dependence on position and time."""
    g = s.M*s.position*(1.+s.time)
    return Exchange(g, g, .5*s.M*s.slip)


class Prescriptions(unittest.TestCase):
    model = Clouds(0., 0., .01, .1)
    q = np.array([[1., 2., 1., 1.], [1., -2., 1., 1.], [1., 0., 1., 1.],
                  [1., 0., 1., 0.], [1., 2., .1, 0.]])
    C = np.tile([.1, 0., .025, 0., 10.], (5, 1))
    C[3] = 0.

    def test_api_mask_comoving_and_diagnostics(self):
        def user(s, model, cooling):
            return Exchange(s.M*model.f_mix, 1., s.drag)

        def count(s, model, cooling):
            return Counts(.3*s.N, .1*s.N)

        model = replace(self.model, law=user, population=count)
        r, n = jax.jit(lambda q, C: coupled_rates(q, C, model, None))(self.q, self.C)
        self.assertEqual(len(r), 8)
        np.testing.assert_array_equal(r.grow, [.2, .2, .2, 0., 0.])
        np.testing.assert_array_equal(r.loss, [1., 1., 1., 0., 0.])
        np.testing.assert_allclose(r.drag, [r.drag[0], -r.drag[0], 0., 0., 0.])
        self.assertGreater(r.drag[0], 0.)
        np.testing.assert_array_equal(n.fragment, [3., 3., 3., 0., 3.])
        np.testing.assert_array_equal(n.coagulate, [1., 1., 1., 0., 1.])
        np.testing.assert_array_equal(n.frequency, 0.)
        np.testing.assert_allclose(r[3:], rates(self.q, self.C, self.model, None)[3:])

    def test_wrapped_default(self):
        cooling = Cooling.power_law(.3, 0., .1)
        reference = rates(self.q, self.C, self.model, cooling)
        for law in ("fb22", fb22, lambda s, m, c: fb22(s, m, c)):
            np.testing.assert_array_equal(reference, rates(self.q, self.C, replace(self.model, law=law), cooling))

    def test_midpoint_clock_and_balance_at_zero_net_mass(self):
        model = replace(self.model, law=recycling)
        x = jnp.array([1., 1.1])
        gravity = (0., 10.)
        V = volumes(x)
        U = V[:, None]*jnp.array([1., -.2, .5*.2**2 + 1./(GAMMA-1), .8])
        C = population(.15*V, .5, x, gravity, model)
        t, dt = 1.2, .01
        h, c, tally, peak = exchange(U, C, x, dt, gravity, model, None, time=t)
        self.assertLess(peak, model.step_fraction)
        self.assertEqual(tally.cloud_grown, tally.cloud_shed)
        self.assertAlmostEqual(tally.cloud_grown, float(dt*C[0, 0]*centers(x)[0]*(1+t+.5*dt)))
        self.assertEqual(c[0, 0], C[0, 0])
        self.assertLess(c[0, 1], C[0, 1])
        self.assertGreater(c[0, 3], 0.)
        self.assertGreater(tally.mix_radiated, 0.)
        np.testing.assert_allclose(h-U+(c-C)[:, :4], [[0., 0., -tally.mix_radiated, 0.]], atol=1.e-15)
        self.assertAlmostEqual(c[0, 2], CP*model.temperature*c[0, 0] + .5*c[0, 1]**2/c[0, 0])

    def test_invalid_rate_shapes_and_signs(self):
        for bad in (Exchange(grow=-1.), Exchange(loss=np.inf), Exchange(drag=-.1), Exchange(grow=np.nan)):
            with self.subTest(bad=bad):
                model = replace(self.model, law=lambda *args: bad)
                r = rates(self.q, self.C, model, None)
                self.assertTrue(np.isnan(np.asarray(r[:3])[:, 0]).any())
                np.testing.assert_array_equal(np.asarray(r[:3])[:, 3:], 0.)
                if bad.drag:
                    self.assertTrue(np.isnan(r.drag[2]))  # Nonzero force at zero slip
        for bad in (Counts(), np.zeros(3), Exchange(grow=np.ones((5, 1))), Exchange(drag=1j)):
            with self.assertRaisesRegex(ValueError, "Cloud"):
                rates(self.q, self.C, replace(self.model, law=lambda *args: bad), None)
        model = replace(self.model, population=lambda *args: Counts(coagulate=-1.))
        _, counts = coupled_rates(self.q, self.C, model, None)
        self.assertTrue(np.isnan(counts.coagulate[0]))

    def test_invalid_custom_law_cannot_advance(self):
        model = replace(self.model, law=lambda *args: Exchange(loss=-1.))
        with self.assertRaisesRegex(FloatingPointError, "cloud rates"):
            simulate(0., 0., 0., clouds=model, n=16, frames=1, end=.001, cooling=None, p0=1.,
                     cold_profile=lambda r: np.column_stack((np.full_like(r, .1), r*0.)))

    def test_custom_law_and_counts_in_a_coupled_run(self):
        model = replace(self.model, law=recycling, population=lambda s, m, c: Counts(.3*s.N, .1*s.N))
        run = simulate(0., 0., 0., clouds=model, n=16, frames=1, end=.001, cooling=None, p0=1.,
                       cold_profile=lambda r: np.column_stack((np.full_like(r, .1), r*0.)))
        self.assertGreater(run["mix_radiated"][-1], 0.)
        self.assertGreater(run["cloud_coagulated"][-1], 0.)
        self.assertAlmostEqual(run["cloud_fragmented"][-1], 3*run["cloud_coagulated"][-1])
        self.assertEqual(run["cloud_shed"][-1], run["cloud_grown"][-1])
        np.testing.assert_allclose(run["residual"], 0., atol=1.e-12)
        np.testing.assert_allclose(run["cold_residual"], 0., atol=1.e-12)


class CloudSetup(unittest.TestCase):
    model = Clouds(.001, .3, 1.e-5, .01, law=Dutta25(.12, False),
                   population=BreakupCoagulation(.2, .03))

    def test_pickle_free_metadata_and_legacy_archives(self):
        def archive(model):
            return {"cloud_"+key: value for key, value in model.metadata().items()}

        saved = io.BytesIO()
        np.savez(saved, **archive(self.model))
        saved.seek(0)
        with np.load(saved, allow_pickle=False) as run:
            self.assertEqual(Clouds.from_run(run), self.model)
            self.assertEqual(run["cloud_law"], "dutta25")
        old = replace(self.model, law="fb22", population="fixed")
        run = archive(old)
        for key in ("cloud_law", "cloud_population", "cloud_law_params", "cloud_population_params"):
            run.pop(key)
        self.assertEqual(Clouds.from_run(run), old)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            Clouds.from_run(dict(run, cloud_law_params="{}"))
        with self.assertRaisesRegex(ValueError, "invalid"):
            Clouds.from_run(dict(archive(self.model), cloud_law_params="null"))
        user = replace(self.model, law=recycling)
        with self.assertRaisesRegex(ValueError, "law=.*original"):
            Clouds.from_run(archive(user))
        self.assertEqual(Clouds.from_run(archive(user), law=recycling), user)

    def test_claim_checks_name_and_all_parameters(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            claim(folder, clouds=self.model)
            claim(folder, clouds=replace(self.model, law=Dutta25(.12, False)))
            for opts in (dict(law="fb22"), dict(law=Dutta25(.11, False)), dict(law=Dutta25(.12, True)),
                         dict(population="fixed"), dict(population=BreakupCoagulation(.2, .04))):
                with self.subTest(opts=opts), self.assertRaisesRegex(ValueError, "different clouds"):
                    claim(folder, clouds=replace(self.model, **opts))
            for model in (None, replace(self.model, law="fb22")):
                with self.assertRaisesRegex(ValueError, "different clouds"):
                    simulate(checkpoint=folder, clouds=model)
            with self.assertRaisesRegex(ValueError, "claim"):
                simulate(checkpoint=folder/"unclaimed", clouds=self.model)

    def test_refuse_unrecorded_callbacks_before_claim(self):
        @dataclass(frozen=True)
        class Override(NG24Loss):
            def __call__(self, *args):
                return Exchange()

        with TemporaryDirectory() as name:
            folder = Path(name)/"refused"
            for opts in (dict(law=Override()), dict(law=recycling),
                         dict(population=lambda *args: Counts())):
                model = replace(self.model, **opts)
                with self.subTest(opts=opts), self.assertRaisesRegex(ValueError, "custom cloud"):
                    bubble(.1, 1., 5., checkpoint=folder, clouds=model)
                self.assertFalse(folder.exists())
                with self.assertRaisesRegex(ValueError, "custom cloud"):
                    simulate(checkpoint=folder, clouds=model)

    def test_cli(self):
        parser = argparse.ArgumentParser(argument_default=argparse.SUPPRESS)
        common_options(parser)
        with TemporaryDirectory() as name:
            args = ["--out", str(Path(name)/"test"), "--clouds", ".001", ".3", "1e-5", ".01"]

            def solve(clouds, history):
                self.assertEqual(clouds, self.model)
                return {"cloud_"+k: v for k, v in clouds.metadata().items()}

            choice = ["--cloud-law", "dutta25", "--cloud-params", '{"f_sat": 0.12, "isobaric": false}',
                      "--cloud-population", "breakup_coagulation",
                      "--population-params", '{"fragment_efficiency": 0.2, "collision_speed": 0.03}']
            with patch.object(parser, "error", side_effect=ValueError):
                for options in (args[:2]+choice, args+choice[2:], args+["--cloud-law", "missing"],
                                args+choice[:3]+["null"], args+choice[:3]+['{"typo": 3}']):
                    with self.subTest(options=options), self.assertRaises(ValueError):
                        run_and_save(parser, solve, vars(parser.parse_args(options)))
            path, _ = run_and_save(parser, solve, vars(parser.parse_args(args+choice)))
            with np.load(path) as run:
                self.assertEqual(Clouds.from_run(run), self.model)

    def test_checkpoint_extension_nondefault_rates(self):
        options = dict(sonic=.1, energy=50., speed=5., n=16, clouds=self.model)
        whole = bubble(**options, end=.004, frames=2)
        with TemporaryDirectory() as name:
            bubble(**options, end=.002, frames=1, checkpoint=name)
            resumed = bubble(**options, end=.004, frames=2, checkpoint=name)
        self.assertGreater(resumed["cloud_coagulated"][-1], 0.)
        self.assertGreater(resumed["cloud_fragmented"][-1], 0.)
        self.assertGreater(resumed["mix_radiated"][-1], 0.)
        np.testing.assert_allclose(resumed["cold_residual"], 0., atol=1.e-12)
        for key in whole.keys() - {"seconds", "advance_seconds"}:
            np.testing.assert_array_equal(resumed[key], whole[key], err_msg=key)
