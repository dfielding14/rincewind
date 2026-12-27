"""Direct stellar transmission along a central ray through a cloudy wind."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.geometry import Flared, describe
from rincewind.radiation import M_H, Units, cloud_transport, hydrogen_transport
from rincewind.radiation.axis import axis_transmission, hydrogen_floor


UNITS = Units(1.e20, 1.e7, 1.4*M_H*1.e60)
BINS = [13.6, 24.59, 54.42, 100.]
STARS = np.array([1.e50, 2.e49, 0.])
CLEAR = [0., 1., 0., 0., 1.]


def wind(tube=None):
    """Same gas and cloud densities in different geometries. Frame zero has no clouds."""
    x = np.array([.05, .45, 1.])
    vol = 4*np.pi/3*np.diff(x**3) if tube is None else tube.moments(x[:-1], x[1:])[0]
    q = np.array([[1., 0., 1., 0.], [.5, 0., .75, 0.]])
    radius = np.array([[.01], [.005]])
    fill = np.array([[.005, .01], [.005, 0.]])
    cold = np.zeros((2, 2, 2, 5))
    cold[1, ..., 0] = fill*vol*q[:, 2]/.015
    cold[1, ..., 4] = fill*vol/(4*np.pi/3*radius**3)
    return dict(t=[0., 1.], edges=[x, x], q=[q, q], cloud_temperature=.015,
                cold_classes=cold, **describe(tube))


class AxisTransmission(unittest.TestCase):
    def test_same_column_and_dilution_as_sphere(self):
        fixed = dict(hot_fractions=[.001, .999, .01, .05, .94],
                     cold_fractions=[[[1., 0., 1., 0., 0.]], [CLEAR]])
        for mode, solve, options in (("fixed", cloud_transport, fixed),
                                     ("hydrogen", hydrogen_transport, dict(rtol=1.e-9))):
            reference = solve(wind(), UNITS, BINS, STARS, cooling=None, **options)
            for tube in (None, Flared(.3, .5, omega=2.), Flared(.3, .5, omega=1.)):
                result = axis_transmission(wind(tube), UNITS, BINS, STARS,
                                           ionization=mode, **options)
                assert_allclose(result["energy"], reference["energy"])
                assert_allclose(result["covering"], reference["covering"], rtol=1.e-12)
                assert_allclose(result["emitted_per_sr"], STARS/(4*np.pi))
                assert_allclose(result["transmitted_per_sr"], reference["escaped"][0]/(4*np.pi),
                                rtol=1.e-12)
                self.assertNotIn("escaped", result)
                if mode == "hydrogen":
                    self.assertLessEqual(result["ion_balance"], options["rtol"])

    def test_first_frame_and_single_class(self):
        data = wind(Flared(.3, .5))
        data["cold_U"] = data.pop("cold_classes")[:, 0]
        first = axis_transmission(data, UNITS, BINS, STARS, frame=0, hot_fractions=CLEAR)
        self.assertEqual(first["covering"], 0.)
        assert_allclose(first["transmitted_per_sr"], first["emitted_per_sr"])
        final = axis_transmission(data, UNITS, BINS, STARS)
        hits = .75*(.005*.4 + .01*.55)/.01
        assert_allclose(final["covering"], -np.expm1(-hits), rtol=1.e-12)

    def test_invalid_inputs(self):
        args = wind(), UNITS, BINS
        with self.assertRaisesRegex(ValueError, "point source"):
            axis_transmission(*args, [STARS, STARS])
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            axis_transmission(*args, -STARS)
        with self.assertRaisesRegex(ValueError, "ionization"):
            axis_transmission(*args, STARS, ionization="other")
        for key in ("distributed", "cooling", "mixing", "rays", "hot_fractions"):
            with self.assertRaisesRegex(TypeError, key):
                axis_transmission(*args, STARS, ionization="hydrogen", **{key: True})
        args[0]["cold_classes"][1, 0, 0, 4] = 0.
        with self.assertRaisesRegex(ValueError, "mass and count"):
            axis_transmission(*args, STARS)

    def test_hydrogen_floor_has_both_limits(self):
        data = wind(Flared(.3, .5))
        previous = 0.
        for strength in (.01, 1., 100., 1.e6):
            args = (data, UNITS, BINS, STARS*strength)
            floor = hydrogen_floor(*args)
            self.assertLessEqual(hydrogen_floor(*args, poisson=False), floor)
            ray = axis_transmission(*args, ionization="hydrogen")
            actual = ray["transmitted_per_sr"].sum()/ray["emitted_per_sr"].sum()
            self.assertGreaterEqual(floor, previous)
            self.assertLessEqual(floor, actual+1.e-9)
            previous = floor
        self.assertGreater(previous, .99999)
        # In the faint limit the clouds are opaque and the hot gas is nearly transparent.
        self.assertGreater(hydrogen_floor(data, UNITS, BINS, STARS*.01), .99*(1.-ray["covering"]))
        self.assertEqual(hydrogen_floor(data, UNITS, [1., 2.], [1.e50]), 1.)
        with self.assertRaises(ValueError):
            hydrogen_floor(data, UNITS, BINS, 0.*STARS)

    def test_unresolved_ionizing_line(self):
        # A broad energy bin must allow for an unresolved line at its soft edge.
        data = wind()
        broad = hydrogen_floor(data, UNITS, [13.6, 1000.], [1.e50])
        edge = hydrogen_floor(data, UNITS, [13.6, 13.61], [1.e50])
        self.assertEqual(broad, edge)

    def test_correlated_screens_can_leave_no_clear_rays(self):
        data = wind()
        data["cold_classes"] *= 2.  # Twice as many clouds of the same size.
        args = (data, UNITS, BINS, .01*STARS)
        self.assertEqual(hydrogen_floor(*args, poisson=False), 0.)
        self.assertGreater(hydrogen_floor(*args), .17)
