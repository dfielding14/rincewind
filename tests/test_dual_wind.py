"""Two turbulent populations in a pressure-confined cloud wind (cgs)."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.cascade import Cascade
from rincewind.clouds import Clouds
from rincewind.feedback import Wake
from rincewind.radhydro import CloudSeed, Medium, Wind, hydrogen


class DualWind(unittest.TestCase):
    def test_stellar_advection_and_wake_pressure(self):
        R, power, stop = 3.e18, 1.e34, 2.e10
        eddies = Cascade(.1, R/10, separate_wakes=True)
        model = Medium(turbulence=eddies, wake=Wake(), clouds=Clouds(0., 0., 1.e29, 7.e11))
        wind = Wind(np.linspace(0., 2*R, 9), R, hydrogen(), medium=model,
                    mass=1.e19, power=power, mode="cie")
        core = wind.inputs.grid.center < R
        start = wind.initial(.2, 2.e6, 1.e7, clouds=CloudSeed(1.e-26),
                             eddies=(1.e6*core, R/10))
        assert_allclose(wind.profile(start)["k_wake"], 0.)
        state = wind.advance(start, stop)
        q = wind.profile(state)
        ks, kw = q["k_stellar"], q["k_wake"]
        self.assertGreater(ks[~core].max(), 0.)  # Stellar eddies crossed the source edge.
        self.assertGreater(kw[core].sum(), 0.)
        self.assertGreater(q["length_stellar"][core].mean(), q["length_wake"][core].mean())
        assert_allclose(q["k"], ks+kw)
        assert_allclose(q["sigma"]**2, 2.*(ks+kw)/3.)
        assert_allclose(q["length"]*q["k"], ks*q["length_stellar"]+kw*q["length_wake"])
        assert_allclose(q["total_pressure"], q["pressure"]+(2./3.)*q["density"]*(ks+kw))
        assert_allclose(wind.phases(state)["temperature"][:, 0], q["temperature"])
        transfers = wind.transfers(state)
        assert_allclose(transfers["stellar_K"], eddies.fraction*power*stop)
        self.assertGreater(transfers["dissipated"], 0.)
        self.assertGreater(transfers["wake"], 0.)
        residual = wind.residuals(state)
        assert_allclose(residual["energy"]/state.initial[2], 0., atol=2.e-12)
        assert_allclose(residual["turbulent_energy"]/transfers["stellar_K"], 0., atol=2.e-12)
