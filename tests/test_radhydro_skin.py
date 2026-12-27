"""Coupled light, heat and material exchange at a cloud surface in cgs."""

import unittest
from dataclasses import replace

import jax
import numpy as np
from numpy.testing import assert_allclose

from dust_inputs import plasma
from rincewind import dust
from rincewind.cascade import Cascade
from rincewind.cloud_laws import MixingParcel
from rincewind.clouds import Clouds, Exchange, RadiatingExchange, Sizes
from rincewind.feedback import Wake
from rincewind.population import Sectional
from rincewind.radhydro import CloudSeed, Medium, Wind, hydrogen, interface, matter


class SkinTests(unittest.TestCase):
    def test_retained_donor_heat(self):
        def cycle(s, model, cooling):
            rate = 1.e-12*s.M
            return RadiatingExchange(rate, rate, .1*rate*s.slip, .1*rate*s.pressure/s.rho)

        R = 1.e18
        clouds = Clouds(0., 0., 1.e28, 8.e11, law=cycle)
        model = Medium(clouds=clouds, layers=3, exchange_depth=.1, skin_heat=1.,
                       cloud_ions=(.9, .1), turbulence=Cascade(.1, R/10), wake=Wake(), implicit=True)
        for invalid in (dict(skin_heat=1.01), dict(implicit=False), dict(exchange_depth=1.)):
            with self.assertRaisesRegex(ValueError, "skin_heat"):
                replace(model, **invalid)
        w = Wind([0., R, 2*R], R, hydrogen([14., 30.]), medium=model,
                 photons=1.e39, self_light=False)
        s = w.initial(1., 1.e6, 2.e7, ions=[0., 1.], clouds=CloudSeed(1.e-25, temperature=1.e4),
                      eddies=(4.e6, R/4))

        # Identical gas on either side of the remnant cutoff. Only the surviving
        # stream can retain heat. Both shells have the same prompt photon yield.
        C = s.medium.cold.at[..., 4].multiply(np.array([100.0001, 99.9999]))
        step = jax.jit(interface.exchange, static_argnames="opt")
        _, _, extra, loss, _, heat = step(w.inputs, w.options, w.grid(s), s.U, s.ions,
                                          s.medium._replace(cold=C), 0., 1.e7)
        self.assertEqual(extra.cold[0, 0, 0], 0.)
        self.assertGreater(heat[1, -1], 0.)
        self.assertEqual(heat.sum(), heat[1, -1])
        all_prompt = (loss+heat.sum())*C[0, :, 0]/C[0, :, 0].sum()
        emitted = all_prompt-heat.sum(1)
        assert_allclose(extra.interface[1]/extra.interface[0], emitted[1]/emitted[0])

        end = w.advance(s, 1.e10)
        t, q = w.transfers(end), w.phases(end)
        for key in ("skin_heat", "wake", "dropout", "partial_loss"):
            self.assertGreater(t[key], 0.)
        assert_allclose(t["mixing_loss"], t["dropout"]+t["partial_loss"])
        # Advection alone can ionize at most 10% of the surface mass.
        self.assertGreater(q["fractions"][:, -1, 1].min(), .25)
        self.assertGreater(q["temperature"][:, -1].min(), 1.5e4)
        self.assertGreater(end.energy[0]-t["mixing_loss"], .5*t["skin_heat"])
        self.assertEqual(end.photons[1].sum(), 0.)
        self.assertGreater(end.photons[2].sum(), 0.)
        r = w.residuals(end)
        for key, norm in (("mass", s.initial[0]), ("energy", t["skin_heat"]),
                          ("turbulent_energy", t["wake"]), ("photons", end.photons[0])):
            assert_allclose(r[key]/norm, 0., atol=2.e-11)

    def test_irradiated_hydrogen_wind(self):
        sizes = Sizes((5.e29, 1.e30), (0., 1.))
        clouds = Clouds(0., 0., sizes, 8.e11, law=MixingParcel(cooling_path=True),
                        population=Sectional(fragment_efficiency=.2))
        model = Medium(clouds=clouds, layers=3, exchange_depth=.1, slip_heat=.5)
        w = Wind([0., 3.e18, 6.e18], 3.e18, hydrogen([15., 20.]), medium=model,
                 mass=1.e20, power=4.e34, photons=1.e46, max_step=5.e8)
        start = w.initial(1., 1.e6, 1.e7, ions=[0., 1.], clouds=CloudSeed([[0.], [3.e-25]]))
        end = w.advance(start, 2.e9)
        q = w.phases(end)
        self.assertTrue(np.all(q["mass"][:, 1] > 0.))  # fragments fill the smaller bin
        ionized = q["fractions"][:, -3:, 1]
        self.assertGreater(np.max(ionized[:, -1]-ionized[:, 0]), .05)
        budget = w.transfers(end)
        for name in ("growth", "shedding", "mixing_loss", "splits"):
            self.assertGreater(budget[name], 0.)
        self.assertGreater(end.medium.interface.sum(), 0.)
        assert_allclose(q["elements"][..., 0], q["mass"], rtol=2.e-12)
        residual = w.residuals(end)
        mass, momentum, energy = start.initial[:3]
        for key, scale in (("mass", mass), ("wind", end.source[3]), ("momentum", momentum),
                           ("energy", energy), ("photons", end.photons[0])):
            assert_allclose(residual[key]/scale, 0., atol=2.e-12)

    def test_stripping_exposes_dust_below_an_ionized_skin(self):
        def strip(s, model, cooling):
            return Exchange(loss=s.M*1.e5/s.radius)

        net = plasma()
        k = np.zeros((1, 2, len(net.photon)))
        grains = dust.mixture(net, sizes=1, optics=dust.Optics([1.e-5], k, k, k))
        clouds = Clouds(0., 0., 1.e29, 8.e11, law=strip)
        model = Medium(clouds=clouds, layers=(.6, .3, .1), exchange_depth=.1, dust=grains)
        w = Wind([0., 1.e18, 2.e18], 1.e18, net, medium=model, self_light=False)
        s = w.initial(1., 1.e6, 1.e7, ions=(net.electrons == 0.), clouds=CloudSeed(1.e-24))
        # Dust-free, singly ionized skin with 19% of the enthalpy and 10% of the mass.
        C = s.medium.cold
        record = np.array(matter.layers(C[..., 5:], model.layers))
        skin = matter.seed(net, grains, (net.electrons == net.weight).astype(float), 0.)
        record[..., -1, :-1] = .1*C[..., :1]*skin
        record[..., -1] *= [.9, .9, 1.9]
        C = C.at[..., 5:].set(record.reshape(C[..., 5:].shape))
        start = s = s._replace(medium=s.medium._replace(cold=C))
        before = w.phases(start)
        step = jax.jit(interface.exchange, static_argnames=("opt",))
        dt = 1.e9
        for time in (0., dt):
            U, ions, extra, loss, peak, _ = step(w.inputs, w.options, w.grid(s), s.U,
                                                  s.ions, s.medium, time, dt)
            self.assertLess(peak, 1.)
            self.assertEqual(loss, 0.)
            s = s._replace(U=U, ions=ions, medium=extra)
        after = w.phases(s)
        shed = after["mass"][:, 0]-before["mass"][:, 0]
        # The rate uses the full volume radius even though the donor is the skin.
        assert_allclose(shed/C[0, :, 0], 2*dt*1.e5/before["cloud_radius"][0], rtol=.01)
        from_skin = after["ions"][:, 0, 1]  # H+ tags the original skin in grams.
        self.assertTrue(np.all(from_skin > .9*shed))
        self.assertTrue(np.all(after["dust_mass"][:, -1] > 0.))
        self.assertTrue(np.all(after["dust_mass"][:, 0] > 0.))
        interior = before["dust_mass"][:, 1]/before["mass"][:, 1, None]
        assert_allclose(after["dust_mass"][:, 0], (shed-from_skin)[:, None]*interior, rtol=1.e-10)
        # The clouds are at rest. Only the donor enthalpy enters the hot energy.
        heat = 2.5*clouds.temperature*(.9*shed+from_skin)
        assert_allclose(s.U[:, 2]-start.U[:, 2], heat, rtol=1.e-10)
        assert_allclose(s.U+extra.cold[0, :, :4], start.U+C[0, :, :4], rtol=2.e-12)
        for key in ("ions", "dust_mass", "grain_count"):
            assert_allclose(after[key].sum(1), before[key].sum(1), rtol=2.e-12)
        assert_allclose(after["elements"]/after["mass"][..., None], 1., rtol=2.e-12)
