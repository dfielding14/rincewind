"""Ion advection in moving shells, including source and boundary exchange."""

import unittest

import numpy as np

from rincewind.radiation.remap import advection, remap, source_weights


NEUTRAL = np.array([1., 0., 1., 0., 0.])
SINGLE = np.array([0., 1., 0., 1., 0.])
STRIPPED = np.array([0., 1., 0., 0., 1.])


class RemapTests(unittest.TestCase):
    def test_redistribute_across_moving_faces(self):
        # The material boundary remains at enclosed mass 1 as the grid changes.
        fractions = np.array([SINGLE, NEUTRAL])
        mass = [1., 2.]
        new_mass = [.25, 1., 1.75]
        out = remap(fractions, mass, new_mass, [0., 0.], 0., STRIPPED, NEUTRAL)
        np.testing.assert_allclose(out, [SINGLE, .75*SINGLE+.25*NEUTRAL, NEUTRAL])
        np.testing.assert_allclose(new_mass @ out, mass @ fractions)

    def test_steady_inflow_translates_front(self):
        # One cell's mass enters the outer edge and leaves the inner edge.
        out = remap([SINGLE, STRIPPED], [1., 1.], [1., 1.], [0., 0.], 1., STRIPPED, NEUTRAL)
        np.testing.assert_array_equal(out, [STRIPPED, NEUTRAL])

    def test_wind_mixing_and_boundary_losses(self):
        mixed = .5*(NEUTRAL+STRIPPED)
        # After injection the inner cell has mass 4. Lose 1 to the sink,
        # keep the next 4 on the grid and expel 2 from the outermost cell.
        out = remap([NEUTRAL, SINGLE], [2., 3.], [2., 2.], [2., 0.], 1., STRIPPED, NEUTRAL)
        np.testing.assert_array_equal(out, [mixed, .5*(mixed+SINGLE)])
        np.testing.assert_allclose([2., 2.] @ out + mixed + 2*SINGLE, 4*mixed + 3*SINGLE)

    def test_small_mass_and_trace_population_survive(self):
        trace = np.array([1.e-22, 1., 1.e-28, 1.e-20, 1.])
        out = remap([NEUTRAL, trace, SINGLE], [1., 2.e-20, 1.],
                    [1., 1.e-20, 1.e-20, 1.], [0., 0., 0.], 0., STRIPPED, NEUTRAL)
        np.testing.assert_allclose(out, [NEUTRAL, trace, trace, SINGLE], rtol=2.e-15, atol=0.)

    def test_source_volume_and_accreted_mass(self):
        data = dict(t=[1., 2., 3.], rsrc=3., source=[26., 0., 100., 26.], sonic=.5,
                    edges=[[1., 2., 3., 4.]]*3, inner_flux=[[-1., 0.], [-3., 0.], [-4., 0.]])
        rate, sink = advection(data)
        np.testing.assert_allclose(rate, [7., 19., 0.])
        np.testing.assert_array_equal(sink, [2., 1.])
        del data["inner_flux"]
        with self.assertRaisesRegex(ValueError, "face_budgets=True"):
            advection(data)

    def test_closed_unpowered_archive(self):
        data = dict(t=[0., 1.], sonic=np.nan, injection=[0., 0., 0.],
                    edges=[[1., 2., 3.]]*2)
        rate, sink = advection(data)
        np.testing.assert_array_equal(rate, [0., 0.])
        np.testing.assert_array_equal(sink, [0.])

    def test_source_face_roundoff(self):
        # A logarithmic grid can perturb the source face in either direction.
        for face in [np.nextafter(3., 2.), np.nextafter(3., 4.)]:
            data = dict(t=[0., 1.], rsrc=3., sonic=np.nan, source=[26., 0., 100., 26.],
                        edges=[[1., 2., face, 4.]]*2)
            rate, _ = advection(data)
            np.testing.assert_allclose(rate, [7., 19., 0.], rtol=2.e-15)

    def test_distributed_source_on_control_grid(self):
        # The second shell has midpoint 2.5 and volume centroid 2.566.
        edges = [1., 2., 3., 4.]
        np.testing.assert_array_equal(source_weights(edges, 2.52), [1., 0., 0.])
        np.testing.assert_allclose(source_weights(edges, 2.6), [7/26, 19/26, 0.])
        with self.assertRaisesRegex(ValueError, "shell center inside"):
            source_weights(edges, 1.1)
