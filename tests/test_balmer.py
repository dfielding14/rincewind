"""Photon and luminosity budgets for a cloudy wind."""
import unittest

import numpy as np

from examples.balmer import balmer
from rincewind.observables import Units


class BalmerExample(unittest.TestCase):
    def test_aperture(self):
        units = Units(.5, 100., 1.e7)
        temp = 1.e4/units.to_radiation(X=1/1.4, mu=.61).temperature
        cold = np.zeros((1, 2, 2, 5))
        # Two classes with different radii and speeds outside 750 pc.
        cold[0, :, 1, 0] = .1
        cold[0, :, 1, 1] = [.2, .4]
        cold[0, :, 1, 4] = [1.e4, 1.e5]
        data = dict(edges=[[.1, 1.5, 3.]], q=[[[1., 0., 1., 0.]]*2],
                    cloud_temperature=temp, cold_classes=cold, rsrc=1.5, t=[0.])
        image, total = balmer(data, units, 1.e53)
        self.assertGreater(total, 0.)
        self.assertGreater(image["outside_aperture"].sum(), .5*total)
        np.testing.assert_allclose(image["shell_luminosity"].sum(), total, rtol=1.e-7)
