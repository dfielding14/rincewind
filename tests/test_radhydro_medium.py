"""Coupled pressure, turbulence, light and grain inventories in cgs."""

import tempfile
import unittest
from pathlib import Path

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from dust_inputs import plasma
from rincewind import dust
from rincewind.cascade import Cascade
from rincewind.cloud_laws import MixingParcel
from rincewind.clouds import Clouds, Sizes
from rincewind.feedback import Wake
from rincewind.geometry import Flared
from rincewind.radhydro.rays import C
from rincewind.radhydro import AdvanceError, CloudSeed, Medium, Wind, columns, hydrogen, intensity

R = 3.e18
edges = np.linspace(0., 2*R, 11)


class MediumTests(unittest.TestCase):
    def check(self, wind, start, state):
        residual = wind.residuals(state)
        scale = np.abs(state.initial)+np.abs(state.source)
        assert_allclose(residual["mass"]/scale[0], 0., atol=2.e-12)
        assert_allclose(residual["wind"]/scale[0], 0., atol=2.e-12)
        assert_allclose(residual["momentum"]/np.sqrt(scale[0]*scale[2]), 0., atol=2.e-12)
        assert_allclose(residual["energy"]/scale[2], 0., atol=2.e-12)
        assert_allclose(residual["photons"]/(state.photons.sum(0)+1.), 0., atol=2.e-12)
        fields = wind.phases(state)
        m = fields["mass"]
        assert_allclose(fields["elements"]/np.maximum(m[..., None], 1.),
                        np.broadcast_to((m > 0.)[..., None], fields["elements"].shape),
                        atol=2.e-12, rtol=2.e-12)
        budgets = wind.transfers(state)
        K = (budgets["stellar_K"]+budgets["eddy_work"]+budgets["wake"]-budgets["dropout"]
             -budgets["dissipated"]-budgets["eddy_export"]-budgets["eddy_limited"])
        assert_allclose(K/scale[2], (state.medium.KL-start.medium.KL)[:, ::2].sum()/scale[2],
                        atol=2.e-12)

    def test_cloud_injection_stops_when_the_launch_shell_fills(self):
        # Stationary, neutral hydrogen at constant pressure, with no exchange.
        clouds = Clouds(1.e25, 0., 1.e29, 1.e11, f_mix=0., f_cool=0.)
        wind = Wind(edges, R, hydrogen(), medium=Medium(clouds=clouds), mode="cie")
        start = wind.initial(1., 1000.)
        volume = 4*np.pi*R**3/3*(clouds.launch_outer**3 - 1.)
        density = wind.profile(start)["pressure"][5] / clouds.temperature
        full = volume*density/clouds.mdot
        with self.assertRaisesRegex(AdvanceError, "dilute model.*shell 5") as caught:
            wind.advance(start, 2*full, limit=100)
        last = caught.exception.state
        self.assertLess(last.medium.peak_filling, 1.)
        assert_allclose(last.time, full, rtol=2.e-8)
        self.check(wind, start, last)

    def test_omitting_extra_physics_recovers_single_phase(self):
        args = dict(mass=1.e19, power=1.e34, photons=1.e41, self_light=True)
        net = hydrogen()
        base = Wind(edges, R, net, **args)
        wind = Wind(edges, R, net, medium=Medium(), **args)
        initial = wind.initial(.2, 1.e6)
        a = base.advance(base.initial(.2, 1.e6), 1.e11)
        b = wind.advance(initial, 1.e11)
        for name in ("U", "ions", "flux", "photons", "energy"):
            x, y = np.asarray(getattr(a, name)), np.asarray(getattr(b, name))
            assert_allclose(x, y, rtol=3.e-9, atol=1.e-13*abs(x).max())
        self.check(wind, initial, b)
        self.assertNotIn("dust_mass", wind.residuals(b))
        self.assertNotIn("dust_injected", wind.transfers(b))


    def test_cloud_growth_and_internal_light_in_sphere(self):
        net = hydrogen()
        law = MixingParcel(stretch=1.)
        model = Medium(clouds=Clouds(1.e18, 2.e6, 1.e29, 7.e11, law=law), layers=3,
                       turbulence=Cascade(.1, R/10, mixing=.3), wake=Wake())
        wind = Wind(edges, R, net, medium=model, mass=1.e19, power=1.e34,
                    photons=1.e42, light_travel=True, age=[0., 1.e10, 3.e10],
                    cloud_scale=[0., 0., 1.])
        start = wind.initial(.2, 2.e6, 1.e7, clouds=CloudSeed(1.e-26))
        a = wind.advance(start, 1.e10)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"wind.npz"
            wind.save(a, path)
            b = wind.resume(path)
        state = wind.advance(a, 1.e11)
        for x, y in zip(jax.tree.leaves(state), jax.tree.leaves(wind.advance(b, 1.e11))):
            assert_array_equal(x, y)
        self.check(wind, start, state)
        assert_allclose(state.source[0], 1.e30+8.e28, rtol=1.e-12)
        self.assertGreater(state.medium.interface.sum(), 0.)
        self.assertGreater(wind.transfers(state)["wake"], 0.)
        self.assertGreater(wind.transfers(state)["growth"], 0.)
        cols = columns(wind, state, [0., R], by_phase=True)
        assert_allclose(cols.sum(1), columns(wind, state, [0., R]))
        self.assertGreater(cols[:, 1:].sum(), 0.)
        self.assertGreater(intensity(wind, state, [0.])["wind"].sum(), 0.)
        field = wind.phases(state)["flux"][:, 1:, 0]
        self.assertGreater(np.max(field[:, -1]-field[:, 0]), 0.)
        sphere = 4*np.pi*wind.phases(state)["cloud_radius"]**2*state.medium.cold[..., 4]
        self.assertTrue(np.any(wind.phases(state)["interface_area"] > 1.00001*sphere))

    def test_stars_and_dust_in_a_tube_with_two_cloud_streams(self):
        net = plasma()
        sigma = np.zeros_like(net.sigma)
        sigma[0, 1] = 2.e-18
        net = net._replace(sigma=sigma)
        k = np.full((1, 2, len(net.photon)), 5.e4)
        optics = dust.Optics(np.array([1.e-5]), k, k, .1*k)
        clouds = Clouds(1.e18, 2.e6, Sizes((1.e29, 2.e30), (.5, .5)), 7.e11)
        model = Medium(clouds=clouds, layers=2, turbulence=Cascade(.1, R/10, separate_wakes=True),
                       wake=Wake(), dust=dust.mixture(net, sizes=2, optics=optics, mixing=True),
                       ambient_dust=.5, scattering=True, exchange_depth=.2)
        wind = Wind(edges, R, net, medium=model, mass=1.e19, power=1.e34,
                    photons=1.e42, geometry=Flared(R, 2*R, 1.), tube=4,
                    material_face=5, material_cells=1, potential=lambda r: -8.e12/(1.+r/R))
        start = wind.initial(.2, 2.e6, 1.e7, clouds=CloudSeed(1.e-26),
                             eddies=(1.e6, R/20))
        state = wind.advance(start, 2.e10)
        self.assertGreater(state.contact_radius, start.contact_radius)
        scale = state.photons.sum(axis=0)*net.photon/C
        err, t = wind.residuals(state), wind.transfers(state)
        assert_allclose(err["light_momentum"]/scale, 0., atol=2.e-12)
        assert_allclose(err["light_energy"]/(C*scale.sum()), 0., atol=2.e-12)
        assert_allclose(err["dust_mass"]/t["dust_initial"], 0., atol=2.e-12)
        self.check(wind, start, state)
        for name in ("wake", "shedding", "infrared", "dust_absorbed", "stellar_K", "scattering_work"):
            self.assertGreater(t[name], 0.)
        self.assertTrue(np.all(t["dust_received"][0] > 0.))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"grains.npz"
            wind.save(state, path)
            assert_array_equal(wind.resume(path).medium.dust_budget, state.medium.dust_budget)
        self.assertTrue(np.all(state.medium.KL[:, ::2].sum(0) > 0.))
        assert_allclose(wind.phases(state)["temperature"][:, 0], wind.profile(state)["temperature"])
        self.assertGreater(state.ions[:, 1].sum(), 0.)
        self.assertGreater(state.medium.peak_filling, 0.)

        def flow(r):
            return np.tile([1.e-24, -1.e5, 1.e-10], (len(r), 1))

        static = wind.initial_flow(flow)
        assert_allclose(wind.profile(static)["pressure"], 1.e-10, rtol=2.e-12)
