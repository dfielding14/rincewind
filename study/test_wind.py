"""Exercise the opt-in diagnostics on small wind and control runs."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np

from rincewind.cli import run_and_save
from rincewind.wind import simulate


class WindDiagnostics(unittest.TestCase):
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

        # Integrate the balance inside the source. Momentum has geometric terms.
        inside = run["edges"][0, 1:] <= run["rsrc"]
        inventory = run["U"][:, inside].sum(axis=1)
        defect = (inventory-inventory[0] + run["launch_flux"]-run["inner_flux"]
                  - run["t"][:, None]*run["source"])
        defect[:, 2] += run["shell_radiated"][:, inside].sum(axis=1)
        np.testing.assert_allclose(defect[:, [0, 2, 3]], 0., atol=1.e-13)

    def test_control_has_no_launch_face(self):
        control = simulate(mdot=0., pdot=0., power=0., sonic=.1, n=16, end=1.e-5, frames=1, face_budgets=True)
        self.assertNotIn("launch_flux", control)
        outer_mass = control["outward"][:, 0] + control["inner_flux"][:, 0]
        np.testing.assert_allclose(outer_mass, -control["inflow"]*control["t"], rtol=1.e-12)

    def test_thermal_limit_only_allows_tightening(self):
        for limit in (0., -.01, .051, np.nan):
            with self.assertRaisesRegex(ValueError, "thermal_limit"):
                simulate(thermal_limit=limit)
