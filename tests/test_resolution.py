"""Small, CPU-only checks of the local length diagnostics."""

import unittest
from unittest.mock import patch

import numpy as np

from rincewind.mesh import field_length, field_spacing, layer_spacing, shell_cells
from rincewind.physics import Cooling, Transport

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
    def test_spacing_limits(self):
        # At rho_edge = 8, the gradient of 3 reduces Spitzer from 1 to 1/4.
        curve = Cooling.power_law(1.5, 0., .25)
        transport = Transport(conductivity=.25, diffusivity=.125, spitzer=32., saturation=.2)
        field = field_length(1, True, 1., np.array([.5, 1.]), np.array([2., 1.]),
                             np.zeros(2), np.array([1.75, .25]), curve, transport, xp=np)
        self.assertAlmostEqual(field, 1/16)
        self.assertEqual(field_spacing(.1, 0., 2., xp=np), .1)
        self.assertEqual(shell_cells(256), (25, 64, 31))
        # Each limit binds once: growth, Field floor, cooling length, maximum width.
        x = np.arange(5.)
        local = np.array([2., .05, .3, 2.])
        widths = layer_spacing(x, x[:-1]+.5, 0, 4, .1, local, 8, 5, xp=np)
        np.testing.assert_allclose(widths, [.35, .1, .3, 1.])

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

    def test_precursor_checks_widest_cell_on_each_side(self):
        run = example()
        run.update(diffusivity=.225, shock_speed=np.ones(4), shock_v_pre=np.zeros(4))
        # Nominal length .15, with the widest upstream cell one away from the jump.
        run["edges"][:, 13] = 1.35
        m = measure(run)
        self.assertEqual(m["precursor_upstream_samples"], 2)
        self.assertAlmostEqual(m["precursor_upstream_cells_p50"], 1.)
        self.assertAlmostEqual(m["precursor_downstream_cells_p50"], 1.5)
        run["diffusivity"] = .45  # The shell truncates the downstream interval.
        self.assertIsNone(measure(run)["precursor_downstream_cells_p50"])

    def test_precursor_requests_and_fallbacks(self):
        run = example()
        x = np.tile(np.linspace(1., 3., 129), (4, 1))
        q = np.tile([1., -1., .1, 0.], (4, 128, 1))
        # The shell tracker is at face 76. The second shock is behind it.
        for i, front in enumerate((90, 74, 90, 90)):
            q[i, 62:70] = [20., .5, .2, 0.]
            q[i, 70:front] = [4., .5, 4., 0.]
        q[2, :, 1] = 0.  # No velocity jump.
        run.update(q=q, edges=x, U=np.zeros_like(q), shock_radius=x[0, [90, 74, 90, 86]],
                   shell_radiated=np.zeros((4, 128)), diffusivity=.003, precursor_cells=4)
        m = measure(run)
        self.assertEqual(m["monitored_layer_frames"], 4)
        self.assertEqual(m["precursor_active_frames"], 2)
        self.assertEqual(m["precursor_no_jump_frames"], 1)
        self.assertEqual(m["precursor_no_room_frames"], 1)
        self.assertEqual(m["precursor_mismatch_frames"], 1)
        q[:, 70] = [1., -1., .01, 0.]  # The shock can remain separate from the cold edge.
        cold = measure(run)
        self.assertEqual(cold["precursor_active_frames"], 2)
        self.assertEqual(cold["warm_samples"], 0)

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
        run.update(inflow=2., parcel_edges=np.arange(5.), parcel_t_shock=[np.nan, np.nan, np.nan, 2.],
                   parcel_t_source=[np.nan, .5, np.nan, np.nan], parcel_r=np.tile([.8, .91, 1.02, 1.18], (4, 1)))
        m = measure(run)
        self.assertEqual(m["shell_labeled_ambient"], 1.)
        self.assertEqual(m["shell_untagged_ambient"], .5)

    def test_field_length_with_cold_exterior(self):
        run = example()
        run["q"][1:, 10] = [1., -1., .01, 0.]  # Cold, outside the compressed band.
        m = measure(run)
        self.assertEqual(m["shell_without_hot_edges_frames"], 3)
        self.assertEqual(m["field_samples"], 3)
        self.assertEqual(m["field_cells_p50"], measure(example())["field_cells_p50"])
        self.assertEqual(m["warm_samples"], 0)
        self.assertEqual(m["cooling_samples"], 0)
        run.update(diffusivity=.075, shock_speed=np.ones(4), shock_v_pre=np.zeros(4))
        m = measure(run)
        self.assertEqual(m["precursor_upstream_samples"], 2)
        self.assertEqual(m["precursor_downstream_samples"], 2)
        run["diffusivity"] = .225  # Downstream length now extends into cold gas.
        self.assertEqual(measure(run)["precursor_downstream_samples"], 0)
        run["q"][1, 7, 2] = .01  # No inner crossing.
        run["q"][2, 10:] = [20., .5, .2, .1]  # Band reaches the domain edge.
        run["q"][3] = run["q"][0]  # No shell.
        self.assertEqual(measure(run)["field_samples"], 0)
