"""Limits of the hydrogen summary projection. No cooling table is needed."""
import unittest

import numpy as np
from scipy.special import ndtr

from .envelope_h import Hydrogen
from .nested import Silicon


class HydrogenTest(unittest.TestCase):
    def test_gaussian(self):
        si = Silicon([.27, .4], source="point", vsys=7., sigma_inst=20.)
        h = Hydrogen(si)
        uv = (60., 3., .75, 1.e14, 12., 5., 18., 7.)
        width = np.sqrt(20**2 + 18**2 + 7**2 + 5**2/2)
        expected = [53., np.sqrt(2*np.log(2))*width, 20 + np.log10(ndtr(53/width))]
        np.testing.assert_allclose(h.summaries(*uv, diameter_NH=1.e20), expected, atol=1.e-5)
        self.assertEqual(h.loglike([382., 111., 20.07]), 0.)
        self.assertEqual(h.loglike([363., 117., 20.07]), -1.)
        self.assertEqual(h.loglike(h.summaries(*uv, diameter_NH=0.)), -np.inf)

    def test_two_peaks(self):
        h = Hydrogen(Silicon([.27, .4, 1.], source="point", vsys=0., sigma_inst=20.))
        uv = ([102., 351.], 1., 1., 1.e14, 25., 2., 0.)
        for i, column in enumerate(([1., .999], [.999, 1.])):
            summary = h.summaries(*uv, diameter_NH=column)
            self.assertAlmostEqual(summary[0], uv[0][i], places=4)
            self.assertAlmostEqual(summary[1], np.sqrt(2*np.log(2)*402), places=4)

    def test_unsmoothed_image(self):
        si = Silicon([.27, .4, 1.], sub=2)
        h = Hydrogen(si, sigma_inst=0.)
        uv = ([75., 234.], 3., [.4, 1.], 1.e14, 40., 2., 32.)
        cols = si.columns(*uv, diameter_NH=1.e20)
        self.assertAlmostEqual(h.summaries(*uv, diameter_NH=1.e20)[2], np.log10(cols["NH_blue"]))
        self.assertAlmostEqual(h.components(*uv, diameter_NH=1.e20)[2].sum()/cols["NH"], 1.)
