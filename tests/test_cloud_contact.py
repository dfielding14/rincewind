"""Follow a cooling shell and two cloud streams in the same flared wind."""
import unittest

import numpy as np

from rincewind.bubble import bubble
from rincewind.budgets import check_budgets
from rincewind.clouds import Clouds, Sizes
from rincewind.geometry import Flared


class ContactWithClouds(unittest.TestCase):
    def test_flared_wind(self):
        sizes = Sizes((1.e-4, 4.e-4), (.5, .5))
        cold = Clouds(mdot=.02, velocity=.3, mass=sizes, temperature=.5*10**-1.5)
        run = bubble(10., 30., 8., n=128, end=1.75, frames=14, clouds=cold,
                     geometry=Flared(1., .5), turbulence=True, shell_cells=12,
                     moving_budgets=True, outer_contact=True)

        self.assertTrue(np.any(run["outer_contact_face"] > 0))
        self.assertLess(max(check_budgets(run).values()), 1.e-9)
        self.assertLess(run["cloud_filling"].max(), .1)
        self.assertTrue(np.all(run["cold_classes"][..., 0] >= 0.))
        self.assertTrue(np.all(np.diff(run["edges"], axis=1) > 0.))
        np.testing.assert_allclose(run["residual"][:, [0, 2]], 0., atol=1.e-7)
