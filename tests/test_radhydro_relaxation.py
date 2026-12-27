"""Finite-speed turbulent fluxes in cgs winds."""

from pathlib import Path
import tempfile
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind.cascade import Cascade
from rincewind.clouds import Clouds, Sizes
from rincewind.feedback import Wake
from rincewind.physics import GAMMA
from rincewind.radhydro import AdvanceError, CloudSeed, Medium, Wind, hydrogen, interface

R = 3.e18
edges = np.linspace(0., 2*R, 11)


def cloud_wind():
    clouds = Clouds(0., 2.e6, Sizes((1.e29, 2.e30), (.5, .5)), 7.e11)
    eddies = Cascade(.1, R/10, mixing=.3, separate_wakes=True, flux_memory=True)
    model = Medium(clouds=clouds, turbulence=eddies, wake=Wake())
    wind = Wind(edges, R, hydrogen(), mode="cie", medium=model, mass=1.e19,
                power=1.e34, material_face=5, material_cells=1)
    start = wind.initial(.2, 2.e6, 1.e7, clouds=CloudSeed(1.e-26), eddies=(1.e6, R/20))
    return wind, start


class TurbulentFluxTests(unittest.TestCase):
    def test_uniform_gas_carries_signed_heat_at_the_wave_timestep(self):
        eddies = Cascade(decay=0., mixing=.5, flux_memory=True)
        wind = Wind(edges, R, hydrogen(), mode="cie", medium=Medium(turbulence=eddies),
                    cie_curve=([1.e3, 1.e8], [0., 0.]))
        start = wind.initial(.2, 1.e6, eddies=(6.e6, R/3))
        p = wind.profile(start)
        assert_array_equal(start.medium.J, np.zeros((10, 3)))
        assert_allclose(p["turbulent_power"]/p["turbulent_heat_cap"].max(), 0., atol=1.e-14)

        # J_e = V sigma e times the signed imbalance. Heat converges at the center.
        signal = np.array([0., 0., .08, .08, .08, -.08, -.08, -.08, 0., 0.])
        heat = p["pressure"]/((GAMMA-1.)*p["density"])
        J = start.medium.J.at[:, 0].set(wind.grid(start).volume*p["sigma"]*heat*signal)
        start = start._replace(medium=start.medium._replace(J=J))
        p = wind.profile(start)
        power = p["turbulent_power"]
        self.assertGreater(power[3], 0.)
        self.assertLess(power[7], 0.)
        self.assertFalse(p["turbulent_flux_clipped"].any())
        self.assertGreater(p["turbulent_flux_ratio"].max(), .08)
        sound = np.sqrt(GAMMA*p["total_pressure"]/p["density"])
        dt = wind.options.cfl*np.min(np.diff(edges)/(1.28*sound))
        with self.assertRaises(AdvanceError) as stopped:
            wind.advance(start, 2.*dt, limit=1)
        state = stopped.exception.state
        assert_allclose(state.time, dt, rtol=1.e-13)
        assert_allclose(state.U[:, 2], start.U[:, 2]-dt*np.diff(power), rtol=2.e-13)

    def test_cloud_exchange_dilutes_signed_flux_in_each_shell(self):
        wind, start = cloud_wind()
        g = wind.grid(start)
        J = g.volume[:, None]*np.array([1.e18, -1.e17, -1.e25, 0.])
        local = jax.jit(interface.exchange, static_argnames=("opt",))
        U, _, extra, *_ = local(wind.inputs, wind.options, g, start.U, start.ions,
                                start.medium._replace(J=J), 0., 1.e9)
        # All shells have the same gas and cloud densities, so gross fractions agree.
        b = wind.transfers(start._replace(medium=extra))
        self.assertGreater(b["growth"], 0.)
        self.assertGreater(b["shedding"], 0.)
        keep = 1.-b["growth"]/(start.U[:, 0].sum()+.5*b["shedding"])
        dilution = (start.U[:, :1]/U[:, :1])**np.array([1., 1., 2./3., 2./3.])
        assert_allclose(extra.J, J*keep*dilution, rtol=2.e-13)

    def test_moving_wind_with_cloud_wakes_restarts_exactly(self):
        wind, start = cloud_wind()
        a = wind.advance(start, 2.e10)
        self.assertGreater(a.contact_radius, start.contact_radius)
        self.assertEqual(a.medium.J.shape, (10, 4))
        self.assertTrue(np.any(a.medium.J[:, 0] != 0.))
        self.assertGreater(wind.transfers(a)["wake"], 0.)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"wind.npz"
            wind.save(a, path)
            b = wind.resume(path)
        state = wind.advance(a, 3.e10)
        for x, y in zip(jax.tree.leaves(state), jax.tree.leaves(wind.advance(b, 3.e10))):
            assert_array_equal(x, y)
        residual = wind.residuals(state)
        for name in ("energy", "turbulent_energy"):
            assert_allclose(residual[name]/(start.initial[2]+state.source[2]), 0., atol=2.e-12)
