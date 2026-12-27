"""A second internal energy reservoir in the dimensionless wind."""

import unittest

import numpy as np

from rincewind.cascade import Cascade
from rincewind.geometry import Flared
from rincewind.wind import simulate


class StirredWind(unittest.TestCase):
    def test_same_euler_flow_but_different_temperature(self):
        setup = dict(mdot=4., pdot=2., power=8., cooling=None, p0=.1, rho0=.5,
                     rin=.01, rsrc=1., rout=5., fixed=True, n=32, end=.8, frames=2,
                     subcycle_enabled=False, geometry=Flared(1., 2.))
        thermal = simulate(**setup)
        run = simulate(**setup, turbulence=Cascade(fraction=.2, length=.3, decay=0.))
        np.testing.assert_allclose(run["U"], thermal["U"], atol=2.e-13)
        np.testing.assert_allclose(run["q"][..., 2]+run["turbulent_pressure"], thermal["q"][..., 2])
        np.testing.assert_allclose(run["turbulent_injected"], .2*7.5*run["t"])
        np.testing.assert_allclose(run["turbulent_pressure"], run["q"][..., 0]*run["sigma"]**2)
        self.assertGreater(run["turbulent_energy"][-1].sum(), .1)
        self.assertTrue(np.all(run["q"][..., 2] > 0.))

    def test_cooling_and_decay_on_a_moving_grid(self):
        run = simulate(turbulence=Cascade(fraction=.15, length=.01, mixing=.1),
                       pdot=0., n=32, end=.015, frames=3, moving_budgets=True)
        self.assertGreater(run["turbulent_dissipated"][-1], 0.)
        self.assertGreater(run["radiated"][-1], 0.)
        self.assertTrue(np.any(run["edges"][0] != run["edges"][-1]))
        total = run["turbulent_energy"].sum(axis=1)
        np.testing.assert_allclose(total + run["turbulent_outward"] + run["turbulent_dissipated"],
                                   run["turbulent_injected"] + run["turbulent_work"], rtol=2.e-12)
        np.testing.assert_allclose(run["residual"][:, 2], 0., atol=2.e-12)
