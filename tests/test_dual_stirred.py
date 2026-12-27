"""Separate driving scales in the dimensionless galactic wind."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind.bubble import bubble
from rincewind.budgets import check_budgets
from rincewind.cascade import Cascade
from rincewind.cc85 import profile
from rincewind.clouds import Clouds
from rincewind.feedback import Wake
from rincewind.physics import Cooling
from rincewind.refine import refine
from rincewind.wind import simulate


def initial(r, q):
    wind = profile(r, 1., 4*np.pi, 8*np.pi)
    return np.column_stack([wind[k] for k in ("rho", "velocity", "pressure")])


class DualStirred(unittest.TestCase):
    def test_stellar_only_reduces_to_one_population(self):
        model = Cascade(.15, .01, mixing=.1)
        options = dict(pdot=0., n=16, end=.005, frames=1)
        one = simulate(**options, turbulence=model)
        two = simulate(**options, turbulence=replace(model, separate_wakes=True))
        self.assertNotIn("separate_wakes", one["turbulence_names"])
        self.assertNotIn("wake_turbulent_energy", one)
        assert_array_equal(two["wake_turbulent_energy"], 0.)
        assert_array_equal(two["stellar_turbulent_energy"], two["turbulent_energy"])
        for key in ("U", "q", "sigma", "turbulent_length", "radiated", "turbulent_dissipated"):
            assert_allclose(two[key], one[key], rtol=1.e-11, atol=1.e-14, err_msg=key)

    def test_wake_stays_downstream_in_a_stirred_wind(self):
        mass = 4*np.pi

        clouds = Clouds(.02*mass, .2, 1.e-4, 3.e-4, launch_inner=2., launch_outer=2.25)
        run = simulate(mass, 0., 2.*mass, fixed=True, perturb=initial,
                       rsrc=1., rout=5., n=34, end=1., frames=2, moving_budgets=True,
                       cooling=Cooling.power_law(.0015, -.7, clouds.temperature),
                       clouds=clouds, wake=Wake(), confinement=True,
                       turbulence=Cascade(.1, .1, mixing=.1, separate_wakes=True))
        star = run["stellar_turbulent_energy"]
        wake = run["wake_turbulent_energy"]
        upstream = run["edges"][-1, 1:] <= 2.
        edge = upstream.sum()
        assert_array_equal(wake[:, upstream], 0.)
        self.assertGreater(star[-1, edge], 0.)
        self.assertGreater(wake[-1, edge], 0.)
        self.assertGreater(run["stellar_turbulent_length"][-1, edge],
                           5.*run["wake_turbulent_length"][-1, edge])
        # The wake boundary must still pass stellar heat and eddy energy.
        for key in ("turbulent_power", "turbulent_k_power"):
            self.assertGreater(abs(run[key][-1, edge]), 0.)
        assert_allclose(run["turbulent_energy"], star+wake)
        assert_allclose((star+wake)*run["turbulent_length"],
                        star*run["stellar_turbulent_length"]+wake*run["wake_turbulent_length"])
        volume = run["U"][..., 0]/run["q"][..., 0]
        assert_allclose(run["pressure_total"], run["q"][..., 2]+(2./3.)*(star+wake)/volume)
        assert_allclose(run["turbulent_residual"], 0., atol=1.e-12)
        assert_allclose(run["residual"], 0., atol=1.e-11)
        self.assertLess(max(check_budgets(run).values()), 1.e-11)

    def test_refine_both_populations(self):
        with TemporaryDirectory() as tmp:
            parent = Path(tmp)/"parent"
            coarse = bubble(.1, 50., 5., n=16, end=.05, frames=1, checkpoint=parent,
                            clouds=Clouds(.001, .3, 1.e-5, .01, launch_inner=.8), wake=Wake(),
                            turbulence=Cascade(.1, .1, separate_wakes=True))
            fine = refine(parent/"00001.npz", n=32, end=.06, frames=1, checkpoint=Path(tmp)/"fine")
        for name in ("stellar", "wake"):
            energy, length = name+"_turbulent_energy", name+"_turbulent_length"
            self.assertGreater(coarse[energy][-1].sum(), 0.)
            assert_allclose(fine[energy][0].reshape(-1, 2).sum(axis=1), coarse[energy][-1])
            assert_allclose(fine[length][0], np.repeat(coarse[length][-1], 2))
        assert_allclose(fine["turbulent_residual"], 0., atol=1.e-11)
        assert_allclose(fine["residual"], 0., atol=1.e-9)

    def test_cold_mass_gain_or_loss_near_marginal_cooling(self):
        mass = 4*np.pi
        clouds = Clouds(.2*mass, .2, 1.e-4, 3.e-4, launch_inner=2., launch_outer=2.25)
        # Independent steady solutions in docs/cascade-tests.md straddle 0.20.
        for separate, rate in ((False, .21297), (True, .18927)):
            model = Cascade(.3, .1, .5, 1./3., separate_wakes=separate)
            run = simulate(mass, 0., 2.*mass, fixed=True, perturb=initial,
                           rin=1.e-4, rsrc=1., rout=8.75, n=256, end=20., frames=10,
                           cooling=Cooling.power_law(.00085, -.7, clouds.temperature),
                           clouds=clouds, wake=Wake(), turbulence=model)
            escape = np.diff(run["cold_outward"][-2:, 0])[0]/(2*mass)
            self.assertAlmostEqual(escape, rate, delta=.004)
