import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.radhydro.focus import Fronts, cuts, estimate


class FrontTests(unittest.TestCase):
    def test_illuminated_slab_and_reserved_skin(self):
        # Inner cold M82 slab. Compare to the independent transfer benchmark.
        f = estimate(1069.147, 1.593941e11, 2.151449e11, 6.944154e-12,
                     2.444547e-17, 7.085282e-22, 7.481688e-22)
        assert_allclose(f, [2.130753e19, 8.010956e21, 1.336597e21], rtol=1.e-6)
        N = 1.2e22
        x = cuts(f, N, 16)
        self.assertEqual((x[0], x[-1]), (0, N))
        self.assertTrue(np.all(np.diff(x) > 0))
        assert_allclose(x[[1, 8, 14]]/N, [.000929857, .0601841, .648573], rtol=1.e-6)
        assert_allclose(cuts(f, N, 12, start=x[4]), x[4:], rtol=1.e-13)

    def test_no_grains_or_no_light(self):
        f = estimate(1.e3, 2.e10, 1.e10, 2.e-13, 0., 0., 0.)
        self.assertEqual(f, Fronts(1.e20, np.inf, np.inf))
        self.assertLess(cuts(f, 1.e22, 8)[1], f.ionized)
        dark = estimate(1.e3, 0., 0., 2.e-13, 2.e-17, 1.e-21, 1.e-21)
        self.assertEqual((dark.ionized, dark.molecular), (0., 0.))
        assert_allclose(cuts(dark, 10., 4, start=2.), [2., 4., 6., 8., 10.])
        # Without dust opacity, line shielding alone gives a finite H I column.
        clear = estimate(1.e3, 0., 1.e10, 2.e-13, 2.e-17, 0., 0.)
        self.assertEqual(clear.ionized, 0.)
        self.assertTrue(0 < clear.molecular < np.inf)

    def test_partial_molecular_transition(self):
        f = Fronts(0., 1.e22, 1.e21)
        x = cuts(f, 9.e21, 12)
        self.assertLess(x[-1] - x[-2], x[1]/2)
        assert_allclose(cuts(f, 9.e21, 1), [0., 9.e21])
        outside = Fronts(1.e50, np.inf, np.inf)
        assert_allclose(cuts(outside, 1.e22, 2), [0., 5.e21, 1.e22])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            estimate(1., 1., -1., 1., 1., 1., 1.)
        with self.assertRaises(ValueError):
            estimate(0., 1., 1., 1., 1., 1., 1.)
        for front in (Fronts(2., 1., 1.), Fronts(1., 2., 0.), Fronts(np.nan, 2., 1.)):
            with self.assertRaises(ValueError):
                cuts(front, 5., 3)
        for count, start in ((0, 0.), (1.5, 0.), (2, 5.), (1, -1.)):
            with self.assertRaises(ValueError):
                cuts(Fronts(1., 2., 1.), 5., count, start=start)
