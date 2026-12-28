"""The material required by steady, radiating surfaces."""

from dataclasses import replace
import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind import layer_depth, radhydro as rh, shear
from rincewind.cloud_laws import _layer_fraction
from test_entropy_drive import example


class BudgetTest(unittest.TestCase):
    def test_uniform_density_and_loss(self):
        h = [0., .2, .5, 1., 2.]
        marker = np.array([0., .4, 1.])
        result = layer_depth.inventory(h, 6., 2., .1, .9, 1., marker, beta=.3)
        volume = (1.-.3)*(.9-.1+.5)/2.
        assert_allclose(1./result.capacity, volume)
        assert_allclose(result.cloud_time, 6.*volume*(2./3.)*(1.-marker))
        assert_allclose(result.wind_time, 6.*volume*(1.+2.*marker)/3.)
        # Negative density, unsupported enthalpy above the wind, bad tracer.
        for rho, slip, m in [(-1., 1., 0.), (1., 8., 0.), (1., 1., 1.1)]:
            assert_allclose(layer_depth.inventory(h, rho, 2., .1, .9, slip, m), 0.)
        with self.assertRaisesRegex(ValueError, "density"):
            layer_depth.inventory(h, None, 2., .1, .9, 1.)
        with self.assertRaisesRegex(ValueError, "inventory"):
            rh.EntropyDrive(inventory="yes")

    def test_repeated_cold_crossing(self):
        # Exact insulated oscillator. It reaches the wind at y=1/3,
        # returns to the cloud enthalpy at y=2/3, then rises again.
        k = .99
        H = 1.-k
        h = np.r_[np.linspace(0., H, 100), 1.]
        loss = 2.*k+(3.*np.pi)**2*(.5*H-np.minimum(h, H))
        density = 1./(.001+h)
        b = layer_depth.inventory(h, density, loss, 0., H, np.sqrt(2.*k))
        y = (np.arange(20000)+.5)/20000.
        x = .5*H*(1.-np.cos(3.*np.pi*y))
        # x'' + 2k = loss(x), so volume per uptake is 1/2.
        mass = (1.-y)*np.interp(x, h, density)
        self.assertLessEqual(.5*b.capacity, 1.)
        self.assertLessEqual(np.mean(mass*(1.-y)), b.cloud_time)
        self.assertLessEqual(np.mean(mass*y), b.wind_time)

    def test_one_turn_above_wind_without_return_to_cloud(self):
        # Insulated, k = .72. The hotter solution crosses the wind
        # enthalpy twice and stays above the cold enthalpy.
        h = np.geomspace(.001, 3., 130)
        args = dict(cold=.0013, hot=.2813, slip=1.2)
        b = layer_depth.inventory(h, 1./h, h**-3., **args)
        profile, = shear.layers(h, 1./h, h**-3., **args)
        self.assertGreater(profile.maximum, args["hot"])
        self.assertLessEqual(profile.wind_time, b.wind_time)
        self.assertLess(b.wind_time, 1.3*profile.wind_time)

    def test_steep_and_irregular_tables(self):
        h = np.geomspace(.01, 3., 100)
        loss = h**-2.
        m = .07
        for rho in (1./h, (1.+.25*np.sin(30.*h))/h):
            for k in (.1, .9):
                args = dict(cold=.015, hot=.015+1.-k, slip=np.sqrt(2.*k))
                b = layer_depth.inventory(h, rho, loss, **args, marker=m, beta=.03)
                profiles = shear.layers(h, rho, loss, **args, to_cloud=.03)
                self.assertTrue(profiles)
                for p in profiles:
                    self.assertLessEqual(p.volume.sum()*b.capacity, 1.+1.e-8)
                    self.assertLessEqual((1.-m)*p.cloud_time, b.cloud_time)
                    self.assertLessEqual(p.wind_time+m*p.cloud_time, b.wind_time)
                    # Much tighter than filling the layer at peak density.
                    self.assertLess(b.wind_time*b.capacity, .2*rho.max())

    def test_share_skin_first_then_open_volume_and_wind(self):
        # Same raw demand on each of two paths. Cloud 1 is short.
        # Shell 1 then runs out of volume and shell 2 of wind mass.
        demand = np.array([[[2., .2, 2.], [2., 2., .2]],
                           [[1., .3, 3.], [1., 3., .3]]])
        rate = .5*np.ones((2, 2, 2))
        factor = _layer_fraction(rate, demand, 2)
        assert_allclose(factor, [[.125, .125], [.25, .25]])
        assert_allclose(factor, _layer_fraction(rate.sum(0), demand, 1))
        assert_allclose(_layer_fraction(rate*.01, demand, 2), 1.)

    def test_windward_shares_budgets_and_light(self):
        first, _ = example(shock=True)
        gas = first.options.medium
        law = replace(gas.clouds.law, annuli=3, bow_shock=True)
        clouds = replace(gas.clouds, law=law)
        cfg = replace(gas, clouds=clouds, skin_heat=.03, layers=2, exchange_depth=.05,
                      shear_drive=rh.EntropyDrive(inventory=True))
        w = rh.Wind([0., 1.e18, 2.e18], 1.e18, rh.hydrogen([13.6, 54.4, 500.]), medium=cfg)
        state = w.initial(1., 1.e6, 5.e7, ions=[0., 1.], eddies=(3.e6, 1.e17),
                          clouds=rh.CloudSeed(1.e-25, temperature=1.5e4))
        c = state.medium
        state = state._replace(medium=c._replace(surface=1.e5*c.surface))
        s, rates = rh.cloud_rates(w, state)
        free = s._replace(layer_demand=None)
        original = law(free, clouds, None)
        self.assertTrue(np.all(rates.grow < original.grow))
        self.assertTrue(np.all(rates.grow > 0.))
        self.assertTrue(np.all(rates.drag >= original.drag))
        assert_allclose(rates.loss, original.loss)
        assert_allclose(law.shares(s), law.shares(free))
        dot = law.shares(s)*rates.grow
        used = (dot[..., None]*s.layer_demand).sum(0)
        self.assertLessEqual(used[..., 0].max(), 1.+1.e-12)
        self.assertLessEqual(used[..., 1:].sum(0).max(), 1.+1.e-12)
        head = rh.windward_bounds(w, state)
        assert_allclose(head["uptake"], rates.grow)
        self.assertTrue(np.all(head["maximum_uptake"] >= original.grow))
        # Empty and trace streams can arise ahead of the resolved clouds.
        mark = np.array([[0.], [1.e-100]])
        trace = c._replace(cold=c.cold*mark[..., None], cloud_K=c.cloud_K*mark[..., None],
                           surface=c.surface*mark, retained_mass=c.retained_mass*mark)
        small, flow = rh.cloud_rates(w, state._replace(medium=trace))
        assert_allclose(flow.grow[0], 0.)
        self.assertTrue(np.all(np.isfinite(small.layer_demand)))
        self.assertTrue(np.all(np.isfinite(flow.grow)))
        end = w.advance(state, 1.e7)
        self.assertGreater(w.transfers(end)["skin_heat"], 0.)
        self.assertGreater(end.medium.interface.sum(), 0.)
        err = w.residuals(end)
        assert_allclose(err["energy"]/end.initial[2], 0., atol=1.e-11)
        assert_allclose(err["photons"]/end.photons[1].sum(), 0., atol=1.e-11)
