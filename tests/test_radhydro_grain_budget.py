"""Measure solid mass changes independently of size and gas transport."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from dust_inputs import plasma
from rincewind import dust
from rincewind.clouds import Clouds, Exchange
from rincewind.radhydro import CloudSeed, Medium, Wind, grain_budget, interface


def cycle(s, model, cooling):
    return Exchange(grow=1.e-13*s.M, loss=1.e-13*s.M)


class SolidBudget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        net = plasma()
        k = np.zeros((1, 2, len(net.photon)))
        model = dust.mixture(net, sizes=2, mixing=True, cooling=0.,
                             optics=dust.Optics([1.e-5], k, k, k))
        clouds = Clouds(1.e17, 1.e6, 1.e29, 8.e9, law=cycle)
        options = Medium(dust=model, clouds=clouds, layers=2, exchange_depth=.1,
                         ambient_dust=.5, wind_dust=.2, cloud_dust=.5)
        R = 1.e18
        cls.wind = Wind([.25*R, R, 2*R], R, net, medium=options, self_light=False,
                        mass=1.e18, power=1.e33, temperature_floor=100.)
        cls.start = cls.wind.initial(1., 2.e6, 1.e7, ions=(net.electrons == 0.),
                                     clouds=CloudSeed(1.e-25, [-1.e6, 1.e6], 100.))

    def test_gross_exchange_at_equal_depletion(self):
        w, s = self.wind, self.start
        dt = 1.e9
        _, _, extra, _, _ = interface.exchange(w.inputs, w.options, w.grid(s), s.U,
                                                s.ions, s.medium, s.time, dt)
        t = w.transfers(s._replace(medium=extra))
        expected = t["dust_initial"][1]*(dt*1.e-13)
        self.assertTrue(np.all(expected > 0.))
        assert_allclose(t["dust_received"], np.stack((expected, expected)), rtol=2.e-12)

    def test_growth_erosion_and_boundaries(self):
        w = self.wind
        end = w.advance(self.start, 1.e9)
        t = w.transfers(end)
        for name in ("dust_initial", "dust_injected", "dust_outer_outflow", "dust_received"):
            self.assertTrue(np.all(t[name] > 0.), name)
        self.assertTrue(np.all(t["dust_inner_outflow"][1] > 0.))
        assert_array_equal(t["dust_outflow"], t["dust_inner_outflow"]+t["dust_outer_outflow"])
        self.assertTrue(np.all(t["dust_accreted"][1] > 0.))
        self.assertTrue(np.all(t["dust_eroded"][0] > 0.))
        assert_allclose(w.residuals(end)["dust_mass"]/t["dust_initial"], 0., atol=2.e-12)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"grains.npz"
            # The custom cycle callback cannot be verified in a fresh process.
            with self.assertRaisesRegex(ValueError, "custom cloud law"):
                w.save(end, path)
            self.assertFalse(path.exists())

    def test_return_of_homogeneous_remnants(self):
        w, s = self.wind, self.start
        model = replace(w.options.medium, exchange_depth=1.)
        options = replace(w.options, medium=model)
        # Move below the minimum mass per cloud while preserving all matter.
        extra = s.medium._replace(cold=s.medium.cold.at[..., 4].multiply(200.))
        _, _, extra, _, _ = interface.exchange(w.inputs, options, w.grid(s), s.U,
                                                s.ions, extra, s.time, 1.e9)
        assert_array_equal(extra.cold, 0.)
        t = w.transfers(s._replace(medium=extra))
        shed, captured = t["dust_received"]
        assert_allclose(captured, t["dust_initial"][1]*1.e-4, rtol=2.e-12)
        assert_allclose(shed-captured, t["dust_initial"][1], rtol=2.e-12)

    def test_opposing_fluxes_and_bin_redistribution(self):
        w, s = self.wind, self.start
        i = len(w.inputs.plasma.weight)
        source = np.zeros((1, i+8))
        flux = np.zeros((2, i+8))
        source[0, i:i+4] = [2., 3., 4., 5.]
        flux[:, i:i+4] = [1., 1., 1., 1.]
        amounts = grain_budget.transport(w.inputs, source, flux)
        assert_array_equal(amounts, [[5., 9.], [2., 2.], [0., 0.], [0., 0.], [2., 2.]])
        before = source[:, None, :]
        after = before.copy()
        after[0, 0, i:i+4] = [4., 1., 0., 9.]
        extra = grain_budget.react(w.inputs, s.medium, before, after)
        assert_array_equal(extra.dust_budget, s.medium.dust_budget)
