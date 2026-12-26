"""Limits of the hydrogen summary projection. No cooling table is needed."""
import unittest

import numpy as np
from scipy.special import ndtr

from .envelope_h import Hydrogen
from .nested import Silicon


class HydrogenTest(unittest.TestCase):
    def test_gaussian(self):
        si = Silicon([0.27, 0.4], source="point", vsys=7.0, sigma_inst=20.0)
        h = Hydrogen(si)
        uv = (60.0, 3.0, 0.75, 1.0e14, 12.0, 5.0, 18.0, 7.0)
        width = np.sqrt(20**2 + 18**2 + 7**2 + 5**2 / 2)
        expected = [53.0, np.sqrt(2 * np.log(2)) * width, 20 + np.log10(ndtr(53 / width))]
        np.testing.assert_allclose(h.summaries(*uv, diameter_NH=1.0e20), expected, atol=1.0e-5)
        self.assertEqual(h.loglike([382.0, 111.0, 20.07]), 0.0)
        self.assertEqual(h.loglike([363.0, 117.0, 20.07]), -1.0)
        self.assertEqual(h.loglike(h.summaries(*uv, diameter_NH=0.0)), -np.inf)

    def test_two_peaks(self):
        h = Hydrogen(Silicon([0.27, 0.4, 1.0], source="point", vsys=0.0, sigma_inst=20.0))
        uv = ([102.0, 351.0], 1.0, 1.0, 1.0e14, 25.0, 2.0, 0.0)
        for i, column in enumerate(([1.0, 0.999], [0.999, 1.0])):
            summary = h.summaries(*uv, diameter_NH=column)
            self.assertAlmostEqual(summary[0], uv[0][i], places=4)
            self.assertAlmostEqual(summary[1], np.sqrt(2 * np.log(2) * 402), places=4)

    def test_unsmoothed_image(self):
        si = Silicon([0.27, 0.4, 1.0], sub=2)
        h = Hydrogen(si, sigma_inst=0.0)
        uv = ([75.0, 234.0], 3.0, [0.4, 1.0], 1.0e14, 40.0, 2.0, 32.0)
        cols = si.columns(*uv, diameter_NH=1.0e20)
        self.assertAlmostEqual(h.summaries(*uv, diameter_NH=1.0e20)[2], np.log10(cols["NH_blue"]))
        self.assertAlmostEqual(h.components(*uv, diameter_NH=1.0e20)[2].sum() / cols["NH"], 1.0)
