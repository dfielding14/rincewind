"""Small, CPU-only checks of the local length diagnostics."""

import unittest
from unittest.mock import patch

import numpy as np

from study.resolution import measure


def example():
    # A pair of compressed cold cells next to two warm cells and a jump.
    x = np.tile(np.arange(1., 18.)/10, (4, 1))
    q = np.tile([1., 0., 1., 0.], (4, 16, 1))
    q[1:, 8:10] = [[10., .5, .1, .7], [20., .5, .2, .1]]
    q[1:, 10:12] = [3., 1., 3., 0.]
    u = np.zeros_like(q)
    u[:, :, 0] = q[:, :, 0]
    u[:, :, 3] = u[:, :, 0]*q[:, :, 3]
    return dict(q=q, U=u, t=np.arange(4.), edges=x, sonic=np.nan, inflow_cut=np.nan,
                shock_radius=np.array([np.nan, 1.3, np.nan, 1.3]), rsrc=.5, rho0=1., inflow=0.,
                cooling=np.array([[.01, 1.], [.02, 1.]]), field_cells=1., cooling_cells=4.,
                conductivity=0., diffusivity=.5, spitzer=0., saturation=0.,
                shell_radiated=np.tile(np.arange(4.)[:, None], (1, 16)))


class TestResolution(unittest.TestCase):
    def test_inflow(self):
        run = example()
        run.update(sonic=1., vc=1., inflow_cut=.25, inflow=2.)
        run["q"][:] = [1., -2., .02, 0.]
        run["q"][:, :2, 2] = .01
        run["shock_radius"][:] = np.nan
        run["q"][3, 4, 2] = .01  # Two eligible crossings in the final output.
        table = (lambda rc: (1., -2., .01), [-3., 3.], [1., 1.])
        with patch("study.resolution._background", return_value=table):
            m = measure(run)
        self.assertAlmostEqual(m["initial_inflow_cells"], .3)
        self.assertAlmostEqual(m["inflow_edge_cells_p10"], .45)
        self.assertEqual(m["inflow_edge_samples"], 2)
        self.assertEqual(m["ambiguous_inflow_frames"], 1)

    def test_shell(self):
        m = measure(example())
        self.assertEqual(m["t_shell"], 1.)
        self.assertEqual(m["shell_mass"], 30.)
        self.assertEqual(m["shell_ejecta"], 9.)
        self.assertEqual(m["shell_ambient"], 21.)
        self.assertEqual(m["shell_samples"], 3)
        self.assertEqual(m["warm_samples"], 2)
        self.assertEqual(m["missing_warm_layer_frames"], 1)
        self.assertEqual(m["warm_cells_p10"], 2)
        self.assertAlmostEqual(m["field_cells_p10"], np.sqrt(.5*.01**2)/.1)
        self.assertAlmostEqual(m["cooling_cells_p10"], 2.5)
        self.assertAlmostEqual(m["warm_loss_fraction_below_target"], 1.)
        self.assertEqual(m["monitored_layer_frames"], 3)
        self.assertEqual(m["cooling_floor_frames"], 0)
        self.assertEqual(m["layer_budget_exceeded_frames"], 3)

    def test_transient_and_missing(self):
        run = example()
        run["q"][2:] = run["q"][0]
        del run["shock_radius"]
        m = measure(run)
        self.assertIsNone(m["t_shell"])
        self.assertIsNone(m["cooling_cells_p10"])
        self.assertIsNone(m["warm_loss_fraction_below_target"])
        self.assertEqual(m["shell_mass"], 0.)
        run["q"][1] = run["q"][0]
        self.assertIsNone(measure(run)["field_cells_p10"])

    def test_final_shell_coverage(self):
        run = example()
        run.update(inflow=2., parcel_edges=np.arange(5.), parcel_t_shock=[np.nan, 1., np.nan, 2.],
                   parcel_r=np.tile([.8, .91, 1.02, 1.18], (4, 1)))
        m = measure(run)
        self.assertEqual(m["shell_labeled_ambient"], 1.)
        self.assertEqual(m["shell_untagged_ambient"], .5)
