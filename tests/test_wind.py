"""Exercise the opt-in diagnostics on small wind and control runs."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from rincewind.cli import run_and_save
from rincewind.diagnostics import source_balance
from rincewind.wind import simulate


class WindDiagnostics(unittest.TestCase):
    def test_checkpoint_keeps_history_and_numbered_outputs_safe(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)/"wind"
            history = out.with_suffix(".hst")
            history.write_bytes(b"original")
            checkpoint = Path(folder)/"restart"
            parser, solve = Mock(), Mock()
            parser.error.side_effect = ValueError
            for options in (dict(out=out, history=True), dict(out=checkpoint/"00001.npz")):
                with self.assertRaises(ValueError):
                    run_and_save(parser, solve, dict(checkpoint=checkpoint, overwrite=True, **options))
            solve.assert_not_called()
            self.assertEqual(history.read_bytes(), b"original")

    def test_existing_history_blocks_run_before_writing(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)/"flow"
            history = out.with_suffix(".hst")
            history.write_bytes(b"previous run")
            parser, solve = Mock(), Mock()
            parser.error.side_effect = ValueError
            with self.assertRaises(ValueError):
                run_and_save(parser, solve, dict(out=out, history=True))
            solve.assert_not_called()
            self.assertEqual(history.read_bytes(), b"previous run")
            self.assertFalse(out.with_suffix(".npz").exists())

    def test_archive_appears_only_when_complete(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)/"flow.npz"
            with patch("numpy.savez_compressed", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                run_and_save(Mock(), lambda history: {}, dict(out=out))
            self.assertFalse(out.exists())

            def slow_solve(history):
                out.write_bytes(b"another run")
                return dict(t=1.)

            with self.assertRaisesRegex(FileExistsError, "flow.partial"):
                run_and_save(Mock(), slow_solve, dict(out=out))
            self.assertEqual(out.read_bytes(), b"another run")
            self.assertEqual(np.load(out.with_suffix(".partial"))["t"], 1.)

    def test_face_budgets_and_progress(self):
        outputs = []
        run = simulate(n=32, end=1.e-4, frames=2, conductivity=1.e-5,
                       face_budgets=True, subcycle_enabled=False, thermal_limit=.025,
                       progress=lambda *row: outputs.append(row))
        np.testing.assert_array_equal(outputs, np.column_stack(
            (run["t"], run["steps"], run["advance_seconds"])))
        self.assertEqual(run["advance_seconds"][-1], run["seconds"])
        self.assertTrue(np.all(np.diff(run["advance_seconds"]) >= 0.))
        self.assertFalse(run["subcycle_enabled"])
        self.assertFalse(run["substeps"].any())
        self.assertLessEqual(run["thermal_peak"].max(), .025)

        defect, _ = source_balance(run)
        np.testing.assert_allclose(defect, 0., atol=1.e-13)

    def test_source_balance_signs(self):
        # The outer cell lies beyond the launch face. Its losses and storage do not count.
        run = dict(t=np.array([0., 2.]), edges=np.array([[.5, 1., 2.]]), rsrc=1.,
                   U=np.array([[[1., 0., 3., 0.], [0., 0., 0., 0.]],
                               [[5., 0., 9., 2.], [30., 0., 90., 4.]]]),
                   source=np.array([5., 0., 10., 5.]), shell_radiated=np.array([[0., 0.], [3., 40.]]),
                   launch_flux=np.array([[0., 0., 0., 0.], [3., 0., 7., 2.]]),
                   inner_flux=np.array([[0., 0., 0., 0.], [-2., 0., -6., -2.]]))
        defect, losses = source_balance(run)
        np.testing.assert_array_equal(defect[-1], [-1., 2., -4.])
        np.testing.assert_array_equal(losses, [0., 3.])

    def test_control_has_no_launch_face(self):
        control = simulate(mdot=0., pdot=0., power=0., sonic=.1, n=16, end=1.e-5, frames=1, face_budgets=True)
        self.assertNotIn("launch_flux", control)
        outer_mass = control["outward"][:, 0] + control["inner_flux"][:, 0]
        np.testing.assert_allclose(outer_mass, -control["inflow"]*control["t"], rtol=1.e-12)

    def test_thermal_limit_only_allows_tightening(self):
        for limit in (0., -.01, .051, np.nan):
            with self.assertRaisesRegex(ValueError, "thermal_limit"):
                simulate(thermal_limit=limit)
