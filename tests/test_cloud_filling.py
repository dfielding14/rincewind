"""Detect failure of the dilute approximation independently of budget errors."""

import unittest
import warnings

import numpy as np

from rincewind.multiphase import check_filling


class TestFilling(unittest.TestCase):
    def test_time_and_location(self):
        run = dict(t=np.array([0., .25, .5]), cloud_filling=np.zeros((3, 5)))
        run["cloud_filling"][1, 3] = .099
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            check_filling(run)
        for peak in [.1, 1.7, np.nan]:
            run["cloud_filling"][1, 3] = peak
            with self.assertWarnsRegex(RuntimeWarning, r"at t=0\.25, cell 3"):
                check_filling(run)
