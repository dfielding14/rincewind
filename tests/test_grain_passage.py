"""Cooling and erosion of both grain donors during capture."""

from dataclasses import replace
from functools import partial
from types import SimpleNamespace
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from dust_inputs import plasma
from rincewind import cloud_skin, dust
from rincewind.cascade import Cascade
from rincewind.cloud_laws import CloudTail, MixingParcel
from rincewind.clouds import Clouds, Sizes
from rincewind.population import Sectional
from rincewind.radhydro import CloudSeed, Medium, Wind, grain_budget, grain_passage, interface, matter
from rincewind.radiation.atoms import K_B, M_H


@partial(jax.jit, static_argnames="opt")
def step(p, opt, s, dt):
    U, ions, extra, loss, error, _ = interface.exchange(
        p, opt, p.grid, s.U, s.ions, s.medium, s.time, dt)
    return s._replace(U=U, ions=ions, medium=extra), loss, error


class Passages(unittest.TestCase):
    def test_exponential_cooling_with_finite_residence(self):
        x = np.array([1., 1.1, 4., 8.])
        for t in (0., .13, 1., 3., None):
            time = np.log(7./1.05)
            end = time if t is None else min(t, time)
            w, lost = grain_passage.time_weights(x, x, 7., 1.05, t)
            self.assertTrue(np.all(w >= 0.))
            assert_allclose(w.sum(), end, atol=1.e-15)
            assert_allclose(w@x, lost, atol=1.e-15)
            assert_allclose(lost, 7.*(-np.expm1(-end)), atol=1.e-15)

    def test_pressure_cancels_on_a_complete_path(self):
        m = dust.mixture(plasma(), sizes=2)
        T = np.geomspace(1.e4, 1.e7, 10)
        call = jax.jit(grain_passage.exposure)
        elapsed, light, delta = call(m, T, 1./T, T, T, T[-1], T[0])
        t, q, x = call(m, T, 10./T, T, 10.*T, T[-1], T[0])
        assert_allclose(elapsed, t*10.)
        assert_allclose(light, q)
        self.assertTrue(np.all(delta > 0.))
        assert_allclose(x, delta, rtol=2.e-13)
        _, _, both = call(None, T, 1./T, T, T, T[-1], T[0])
        assert_allclose(delta, both[m.material], rtol=2.e-13)

    def test_stalled_cooling_and_invalid_path(self):
        m = dust.mixture(plasma(), sizes=2)
        T = np.array([1.e6, 3.e6])
        power = np.array([1., 0.])
        args = (m, T, 1., T, power)
        for end in [T[0], .5*T[0]]:
            t, q, x = grain_passage.exposure(*args, T[1], end)
            self.assertTrue(np.isinf(t))
            self.assertEqual(q, 0.)
            assert_array_equal(x, 0.)
        t, q, x = grain_passage.exposure(*args, T[1], T[0], limit=1.e10)
        assert_allclose(t, 1.e10)
        self.assertEqual(q, 0.)
        assert_allclose(x, 1.e10*dust.sputtering(m, 1., T[1]))

    def test_cooling_into_a_stall(self):
        energy, power = np.array([1., 2.]), np.array([0., 1.])
        for t in [1.e-12, .1, 1.e17]:
            w, q = grain_passage.time_weights(energy, power, 2., 1., t)
            assert_allclose(w.sum(), t, rtol=1.e-13)
            assert_allclose(q, -np.expm1(-t), rtol=1.e-13)
            assert_allclose(w@power, q, rtol=1.e-13)

    def wind(self, enabled=True, weights=(.3, .7), law=None, sizes=None, speed=0., track_area=False):
        n = plasma()
        impact, alpha = np.zeros_like(n.impact), np.zeros_like(n.alpha)
        impact[:, 0], alpha[:, 1] = 1.e-12, 1.e-12
        n = n._replace(impact=impact, alpha=alpha, power=np.ones_like(n.power)*1.e-22)
        n.bands[..., 0] = .3*n.power/n.photon[0]
        x = (n.electrons == 0.).astype(float)
        x[:2] = .5
        theta = 1.e4*K_B*(x@(n.weight+n.electrons))
        law = law or MixingParcel(cooling_path=True, deterministic=True, residence=12.)
        sizes = sizes or Sizes([1.e33, 1.e34], [.3, .7])
        clouds = Clouds(0., 0., sizes, theta, law=law, f_cool=.15, f_mix=.015)
        grains = dust.mixture(n, sizes=4, mixing=True, track_area=track_area)
        m = Medium(clouds=clouds, cloud_ions=tuple(x), dust=grains, ambient_dust=.3,
                   layers=2, capture_dust=enabled, slip_heat=.8, interface_light="path")
        wind = Wind([0., 1.e18, 2.e18], 1.e18, n, medium=m, self_light=False)
        seed = CloudSeed(np.array(weights)[:, None]*1.e-22, speed, temperature=1.e4)
        return wind, wind.initial(100., 1.e7, 6.e7, ions=x, clouds=seed)

    def test_both_donors_and_repeated_passages(self):
        w, start = self.wind()
        control, old = self.wind(False)
        plain, energy, _ = step(control.inputs, control.options, old, 1.e10)
        first, emitted, change = step(w.inputs, w.options, start, 1.e10)
        assert_allclose(plain.U, first.U)
        assert_allclose(energy, emitted)
        photons = first.medium.interface
        assert_allclose(photons, plain.medium.interface)
        self.assertGreater(photons.sum(), 0.)
        self.assertLess((photons@w.inputs.plasma.photon).sum()*1.e10, emitted)
        assert_allclose(plain.ions, first.ions)
        net, layers = w.inputs.plasma, w.options.medium.layers
        before, now = [matter.layers(q.medium.cold[..., 5:], layers)[..., :len(net.weight)]
                       for q in (plain, first)]
        assert_allclose(before@net.binding, now@net.binding)
        self.assertLess(change, 1.)
        second = step(w.inputs, w.options, first, 1.e10)[0]
        b0 = w.transfers(first)
        b = w.transfers(second)
        loss = b["dust_capture_eroded"]
        processed = b["dust_capture_processed"]
        self.assertTrue(np.all(loss > b0["dust_capture_eroded"]))
        self.assertTrue(np.all(loss <= processed))
        self.assertTrue(np.all(loss > 0.))
        assert_allclose(b["dust_eroded"][1], loss.sum(0))
        assert_array_equal(b["dust_eroded"][0], 0.)
        original = grain_budget.inventory(w.inputs, start.medium)
        error = grain_budget.residual(w.inputs, second.medium)
        assert_allclose(error/original, 0., atol=2.e-13)
        q = w.phases(second)
        self.assertTrue(np.all(q["dust_mass"] >= 0.))
        assert_allclose(q["elements"]/q["mass"][..., None], 1., rtol=2.e-13)

    def test_hot_grains_stripped_in_the_same_step_do_not_return(self):
        # One stream in identical conditions across cells. The fraction
        # of the gross hot intake retained is the same in each cell.
        w, start = self.wind(weights=(1., 0.))
        after, _, change = step(w.inputs, w.options, start, 1.e10)
        self.assertLess(change, 1.)
        budget = w.transfers(after)
        m, end = [state.medium.cold[..., 0].sum() for state in (start, after)]
        ac = end+np.sqrt(m*end)
        retained = ac/(ac+budget["shedding"])
        self.assertLess(retained, 1.)
        assert_allclose(budget["dust_capture_processed"][0],
                        retained*budget["dust_received"][1], rtol=2.e-13)
        assert_array_equal(after.medium.cold[1], 0.)

    def test_only_paid_cooling_counts(self):
        w, state = self.wind()
        c = state.medium.cold[0, :1, 5:]/state.medium.cold[0, :1, :1]
        theta = w.options.medium.clouds.temperature
        parcel = SimpleNamespace(
            passive_hot=c, passive_cold=c, present=np.array([True]), active=np.array([True]),
            pressure=1., rho=1./(1000.*theta), temperature=theta,
            temperature_ratio=np.array([1000.]), slip=0.)
        shifts = grain_passage._returned(
            w.inputs, w.options, parcel, np.array([0., 1.e13, 1.e16]))
        assert_array_equal(shifts[0], 0.)
        self.assertTrue(np.all(shifts[1] > 0.))
        self.assertTrue(np.all(shifts[1] < shifts[2]))

        # Even if all donor enthalpy is retained, early eddy dissipation
        # still pays for a finite passage. Omit slip in this experiment.
        parcel.sigma, parcel.inv_capture = 3.e7, 1.
        for eta in (0., 1.):
            model = replace(w.options.medium, turbulence=Cascade(), capture_eddy_heat=eta)
            opt = replace(w.options, medium=model)
            unit = np.ones((1, 1))
            _, (_, lost), _ = grain_passage.erode(
                w.inputs, opt, parcel, unit, 10.*unit, 0., c, c, 11.*c[None],
                duration=1., hot_mass=unit[0], slip=0., protected=0.)
            self.assertEqual(lost.sum() > 0., bool(eta))

    def test_finite_reservoirs(self):
        # Two streams with an overlapping demand on the hot donor.
        sampled = grain_passage._sample(
            np.array([2., 1.]), np.array([4., 20.]), 2., np.array([.5, .25]), 3.)
        assert_allclose(sampled, [.5, .5])
        assert_allclose(sampled[0]/.5 + sampled[1]/.25, 3.)
        stalled = grain_passage._sample(np.ones(2), np.ones(2), 1., np.zeros(2), 1.)
        assert_array_equal(stalled, 0.)

    def test_cohort_capacity_and_unexposed_clouds(self):
        w, state = self.wind()
        p, opt = w.inputs, w.options
        c = state.medium.cold[:1, :1, 5:]/state.medium.cold[:1, :1, :1]
        y = np.concatenate((state.ions[:1], state.medium.grains[:1]), -1)/state.U[:1, :1]
        h = matter.distribute(y, np.zeros(1), opt.medium.layers)
        theta = opt.medium.clouds.temperature
        # A contrast of 900 and feed coefficients in the ratio 0.1
        # require three grams of resident material per incoming gram.
        s = SimpleNamespace(passive_hot=h, passive_cold=c, present=np.ones((1, 1), bool), active=True,
                            pressure=1., rho=1./(900.*theta), temperature=theta,
                            temperature_ratio=900., slip=0., inv_capture=10.)
        H = np.array([0., .1])[:, None, None]
        C = np.array([2., .15])[:, None, None]
        before = H[..., None]*h + C[..., None]*c
        new, budget, fraction = grain_passage.erode(
            p, opt, s, H, C, 1.e16, h, c, before, duration=1., hot_mass=10.,
            slip=0., protected=0.)
        # The first cohort never participated. The other can process
        # only half its hot donor. The step test uses the parent demand.
        assert_array_equal(new[0], before[0])
        self.assertTrue(np.all(budget[1] > 0.))
        assert_allclose(fraction, .3/2.15)
        assert_allclose(budget[0], [.05*grain_budget.layers(p, h)[0],
                                    .15*grain_budget.layers(p, c)[0, 0]])
        loss = grain_budget.layers(p, before-new).sum((0, 1, 2))
        assert_allclose(loss, budget[1].sum(0), rtol=2.e-13)
        x = matter.layers(new, opt.medium.layers)[..., :-1].sum(-2)
        assert_allclose(matter.elements(p.plasma, p.medium.grains, x)/(H+C)[..., None],
                        1., rtol=2.e-13)

    def test_tail_criterion(self):
        w, start = self.wind(law=CloudTail(cooling_fraction=.98))
        state, _, error = step(w.inputs, w.options, start, 1.e10)
        self.assertLess(error, 1.)
        t = w.transfers(state)
        self.assertTrue(np.all(t["dust_capture_eroded"] > 0.))
        assert_allclose(grain_budget.residual(w.inputs, state.medium)/t["dust_initial"],
                        0., atol=2.e-13)
        self.assertTrue(np.all(state.medium.retained_mass <= state.medium.cold[..., 0]))

    def test_step_refinement(self):
        w, start = self.wind()
        self.assertGreater(step(w.inputs, w.options, start, 1.e12)[2], 1.)
        removed = []
        for n in [1, 2, 4]:
            state = start
            for _ in range(n):
                state, _, error = step(w.inputs, w.options, state, 1.e11/n)
                self.assertLess(error, 1.)
            removed.append(w.transfers(state)["dust_capture_eroded"].sum())
        delta = np.diff(removed)
        assert_allclose(delta[1]/delta[0], .5, atol=.05)

    def test_survivor_moves_into_bin_of_a_dissolved_cloud(self):
        sizes = Sizes([1.e33], [1.]).resolve_velocity([.1])
        w, s = self.wind(law=CloudTail(cooling_fraction=.98),
                         sizes=sizes, speed=[[0.], [1.e3]])
        m = w.options.medium
        sorted_model = replace(m, clouds=replace(m.clouds, population=Sectional()))
        # Reduce cloud mass per head below the removal threshold in bin 1.
        start = s._replace(medium=s.medium._replace(cold=s.medium.cold.at[1, :, 4].multiply(110.)))
        fixed = step(w.inputs, w.options, start, 1.e9)[0]
        moved = step(w.inputs, replace(w.options, medium=sorted_model), start, 1.e9)[0]
        assert_array_equal(fixed.medium.cold[1], 0.)
        assert_array_equal(moved.medium.cold[0], 0.)
        assert_allclose(moved.medium.cold[1], fixed.medium.cold[0], rtol=2.e-13)
        assert_allclose(moved.medium.grains, fixed.medium.grains, rtol=2.e-13)
        assert_allclose(moved.medium.dust_budget, fixed.medium.dust_budget, rtol=2.e-13)
        budget = w.transfers(moved)
        self.assertGreater(budget["dissolved"], 0.)
        self.assertGreater(budget["dust_capture_eroded"].sum(), 0.)
        assert_allclose(grain_budget.residual(w.inputs, moved.medium)/budget["dust_initial"],
                        0., atol=2.e-13)

    def test_return_and_binary_events(self):
        w, start = self.wind(law=CloudTail(cooling_fraction=.98), speed=[[0.], [2.e6]])
        m = w.options.medium
        population = Sectional(fragment_efficiency=.3, stick_probability=.5)
        model = replace(m, clouds=replace(m.clouds, population=population))
        state, _, error = step(w.inputs, replace(w.options, medium=model), start, 1.e9)
        self.assertLess(error, 1.)
        t = w.transfers(state)
        for key in ("splits", "mergers", "growth", "shedding"):
            self.assertGreater(t[key], 0.)
        self.assertTrue(np.all(t["dust_capture_eroded"] > 0.))
        q = w.phases(state)
        assert_allclose(q["elements"]/q["mass"][..., None], 1., rtol=2.e-13)
        assert_allclose(grain_budget.residual(w.inputs, state.medium)/t["dust_initial"],
                        0., atol=2.e-13)

    def test_skin_donors_reassemble_the_exact_layer_records(self):
        weights = np.array([.5, .3, .2])
        U = np.ones((2, 13))
        C = np.ones((2, 2, 14))
        C[..., 5:] = np.arange(1., 37.).reshape(2, 2, 9)
        G = np.array([[.10, .03], [.08, 0.]])
        L = np.array([[.05, .09], [.08, 0.]])
        _, final, _, boundary, _ = cloud_skin.exchange(weights, U, C, G, L, donors=True)
        hot, skin, h, c, core = cloud_skin.retained_donors(weights, C, G, L, boundary)
        self.assertTrue(np.all(hot <= G))
        self.assertTrue(np.all(skin <= weights[-1]))
        self.assertTrue(np.all(core >= 0.))
        assert_allclose(hot[..., None]*h+skin[..., None]*c+core, final, rtol=2.e-15)
        # Growth moves both boundary donors inward. Stripping moves
        # some of the original protected material into the surface.
        self.assertGreater(h[0, 0, 0], 0.)
        self.assertGreater(c[0, 0, 0], 0.)
        self.assertGreater(core[0, 1, -3], 0.)

    def test_mixing_skin_and_reserved_heat(self):
        w, s = self.wind(law=CloudTail(cooling_fraction=.98))
        m = replace(w.options.medium, implicit=True, exchange_depth=.25, skin_heat=.1)
        # Lower the interior temperature and warm the outer quarter,
        # preserving the total thermal enthalpy.
        C = s.medium.cold
        layers = matter.layers(C[..., 5:], m.layers)
        warm = layers.at[..., -1].multiply(np.array([.1, 3.7]))
        start = s._replace(medium=s.medium._replace(
            cold=C.at[..., 5:].set(warm.reshape(C[..., 5:].shape))))
        state, _, error = step(w.inputs, replace(w.options, medium=m), start, 1.e9)
        self.assertLess(error, 1.)
        t = w.transfers(state)
        self.assertGreater(t["skin_heat"], 0.)
        self.assertTrue(np.all(t["dust_capture_eroded"] > 0.))
        q = w.phases(state)
        assert_allclose(q["elements"]/q["mass"][..., None], 1., rtol=2.e-13)
        assert_allclose(grain_budget.residual(w.inputs, state.medium)/t["dust_initial"],
                        0., atol=2.e-13)
        full = replace(m, skin_heat=1.)
        kept = step(w.inputs, replace(w.options, medium=full), start, 1.e9)[0]
        assert_array_equal(w.transfers(kept)["dust_capture_eroded"], 0.)

    def test_transport_and_erosion_of_grain_area(self):
        w, start = self.wind(track_area=True)
        m = replace(w.options.medium, implicit=True, exchange_depth=.25, skin_heat=.1)
        state, _, _ = step(w.inputs, replace(w.options, medium=m), start, 1.e9)
        q, t = w.phases(state), w.transfers(state)
        self.assertTrue(np.all(t["dust_capture_eroded"] > 0.))
        self.assertTrue(np.all(t["dust_received"] > 0.))
        self.assertLess(q["grain_area"].sum(), w.phases(start)["grain_area"].sum())
        assert_allclose(q["elements"]/q["mass"][..., None], 1., rtol=2.e-13)
        assert_allclose(grain_budget.residual(w.inputs, state.medium)/t["dust_initial"],
                        0., atol=2.e-13)

    def test_enriched_wind_and_dusty_skin(self):
        base, _ = self.wind(law=CloudTail(cooling_fraction=.98))
        net = base.inputs.plasma
        # The synthetic cooling rate stays large even below 10,000 K.
        model = replace(base.options.medium, dust=base.inputs.medium.grains,
                        implicit=True, exchange_depth=.25, skin_heat=.1, cloud_floor=1.e4)
        x = np.asarray(model.cloud_ions)
        w = Wind([0., 1.e18, 2.e18], 1.e18, net, medium=model, self_light=False,
                 mass=1.e22, power=1.e38, injected=x, enrichment={8: 3., 26: .5})
        seed = CloudSeed(1.e-22, 0., 1.e4)
        start = w.initial(100., 1.e7, 6.e7, ions=x, clouds=seed)
        end = w.advance(start, 1.e9)
        q, b = w.phases(end), w.transfers(end)
        self.assertTrue(np.all(b["dust_capture_eroded"] > 0.))
        local = q["elements"]/q["mass"][..., None]
        self.assertGreater(local[0, 2, 2], 1.+1.e-7)  # oxygen in the skin
        self.assertLess(local[0, 2, -1], 1.-1.e-7)    # iron in the skin
        grams = net.nuclei*net.atomic_weight*M_H
        assert_allclose(local @ grams, 1., rtol=2.e-12)
        err = w.residuals(end)
        assert_allclose(err["element_mass"]/(start.initial[0]*grams), 0., atol=2.e-12)
        assert_allclose(err["energy"]/start.initial[2], 0., atol=2.e-12)
        assert_allclose(err["dust_mass"]/b["dust_initial"], 0., atol=2.e-12)

    def test_validate_path(self):
        with self.assertRaisesRegex(ValueError, "deterministic"):
            Medium(capture_dust=True)
        law = MixingParcel(cooling_path=True, deterministic=True)
        model = Medium(clouds=Clouds(0., 0., 1.e30, 1.e11, law=law), capture_dust=True)
        with self.assertRaisesRegex(ValueError, "mixture"):
            Wind([0., 1.e18, 2.e18], 1.e18, plasma(), medium=model)
