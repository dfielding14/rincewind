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
        np.testing.assert_allclose(total + run["turbulent_outward"] + run["turbulent_dissipated"]
                                   + run["turbulent_limited"],
                                   run["turbulent_injected"] + run["turbulent_work"], rtol=2.e-12)
        np.testing.assert_allclose(run["residual"][:, 2], 0., atol=2.e-12)

    def test_cloud_wakes_can_supply_all_the_turbulence(self):
        from rincewind.budgets import check_budgets
        from rincewind.clouds import Clouds
        from rincewind.feedback import Wake

        clouds = Clouds(.002, .3, 1.e-7, .0025, launch_inner=.9)
        run = simulate(turbulence=Cascade(mixing=.1), wake=Wake(), clouds=clouds,
                       geometry=Flared(.04, .1), rho0=.01, n=32, end=.01, frames=2,
                       moving_budgets=True, confinement=True)
        expected = (run["cold_U"][..., 0]/run["U"][..., 0]
                    * clouds.temperature*run["q"][..., 0]/run["pressure_total"])
        np.testing.assert_allclose(run["cloud_filling"], expected)
        np.testing.assert_array_equal(run["turbulent_injected"], 0.)
        for k in ("turbulent_dissipated", "turbulent_wakes", "turbulent_dropout"):
            self.assertGreater(run[k][-1], 0.)
        self.assertGreater(run["mix_radiated"][-1], run["turbulent_dropout"][-1])
        np.testing.assert_allclose(run["turbulent_residual"], 0.,
                                   atol=1.e-12*run["turbulent_wakes"][-1])
        np.testing.assert_allclose(run["residual"], 0., atol=1.e-11)
        self.assertLess(max(check_budgets(run).values()), 1.e-10)

    def test_refine_a_stretched_cloud_and_turbulent_wind(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from rincewind.bubble import bubble
        from rincewind.cloud_laws import MixingParcel
        from rincewind.clouds import Clouds
        from rincewind.feedback import Wake
        from rincewind.refine import refine

        clouds = Clouds(.001, .3, 1.e-5, .01, launch_inner=.8, law=MixingParcel(stretch=1.))
        with TemporaryDirectory() as tmp:
            parent = Path(tmp)/"parent"
            coarse = bubble(.1, 50., 5., n=16, end=.05, frames=1, checkpoint=parent,
                            clouds=clouds, wake=Wake(), confinement=True,
                            turbulence=Cascade(fraction=.1, length=.1))
            fine = refine(parent/"00001.npz", n=32, end=.06, frames=1, checkpoint=Path(tmp)/"fine")
        for key in ("cloud_surface", "turbulent_energy"):
            np.testing.assert_allclose(fine[key][0].reshape(-1, 2).sum(axis=1), coarse[key][-1])
            self.assertGreater(fine[key][-1].sum(), 0.)
        np.testing.assert_allclose(fine["turbulent_residual"], 0., atol=1.e-11)
        np.testing.assert_allclose(fine["residual"], 0., atol=1.e-9)
