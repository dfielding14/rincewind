"""Check the supply of wind gas to overlapping cooling layers."""
from dataclasses import replace
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from rincewind import cloud_sources, radhydro as rh
from rincewind.cloud_laws import CloudTail, share_wind, stagnation_excess
from rincewind.clouds import Clouds, Sizes, local, rates, sphere_measure
from rincewind.physics import GAMMA


class WindSupply(unittest.TestCase):
    def test_mixture_weights_follow_capture_in_each_shell(self):
        ratios = rh.MixingRatios(hot=(.25, .75), cold=(.7, .3))
        law = CloudTail(ratios=ratios, overlap="chord")
        model = Clouds(0., 0., Sizes((1., 2.), (.5, .5)), 1., law=law, f_cool=.3)
        q = np.tile([1., 12., 100., 0.], (2, 1))
        C = np.tile([400.*np.pi/3., 0., 0., 0., 1.], (2, 2, 1))
        # Two paths, two streams, two cells. One path has stalled.
        times = np.array([[[1., 4.], [5., 2.]], [[8., 0.], [.2, .3]]])
        inv = np.divide(1., times, where=times > 0., out=np.zeros_like(times))
        mass = np.array([10., 30.])
        s = local(q, C, model, None, volume=mass+8.*np.pi/3., hot_mass=mass,
                  retained_mass=C[..., 0]/8., surface=2.*sphere_measure(C),
                  fields=lambda s: dict(inv_capture=inv))
        raw = law.shares(s)*law(s, model, None).grow
        for policy in ("reserve", "interrupt"):
            limited = replace(law, supply=policy)
            config = replace(model, law=limited)
            restored = Clouds.from_run({"cloud_"+k: v for k, v in config.metadata().items()})
            self.assertEqual(config, restored)
            waiting = ((raw*times).sum((0, 1)) if policy == "reserve" else
                       times*raw.sum((0, 1)))
            expected = raw/(1.+waiting/mass)
            rate = limited(s, config, None)
            assert_allclose(rate.grow, expected.sum(0), rtol=2.e-14)
            assert_allclose(limited.shares(s)*rate.grow, expected, rtol=2.e-14)

    def test_both_rules_bound_the_amount_of_hot_gas_cooling(self):
        mass = np.array([1., 1.e-9, 1.e16])
        grow = np.broadcast_to([[.3], [.9], [.8], [0.]], (4, 3))
        inverse = np.array([50., 5., .25, 0.])[:, None]
        time = np.array([.02, .2, 4., 0.])[:, None]
        adjusted = []
        for rule in ("reserve", "interrupt"):
            evaluate = jax.jit(lambda G, c, M: share_wind(G, c, M, rule))
            rate = evaluate(grow, inverse, mass)
            fraction = (rate*time).sum(0)/mass
            self.assertTrue(np.all(fraction <= 1.))
            assert_allclose(rate.sum(0)/grow.sum(0), 1.-fraction, atol=1.e-14)
            assert_allclose(rate[:, -1], grow[:, -1], rtol=1.e-14)
            # Split each population and scale the volume by the same factor.
            half = evaluate(np.tile(grow/2., (2, 1)), np.tile(inverse, (2, 1)), mass)
            assert_allclose(half[:4]+half[4:], rate)
            assert_allclose(evaluate(.25*grow, inverse, .25*mass), .25*rate)
            adjusted.append(rate)
        reserve, interrupt = adjusted
        assert_allclose(reserve[:, 0], grow[:, 0]/(1.+3.386))
        assert_allclose(interrupt[:, 0], grow[:, 0]/(1.+2.*time[:, 0]))
        self.assertGreater(interrupt[:, 0].sum(), reserve[:, 0].sum())
        self.assertLess(interrupt[2, 0], reserve[2, 0])

    def test_reservation_is_sensitive_to_a_path_about_to_stall(self):
        # With slow cooling, growth scales as the square root of the
        # inverse time. The reserved inventory can therefore diverge.
        clock = jnp.array([[1., 1.], [1.e-12, 0.]])
        grow = jnp.sqrt(clock)
        reserve = share_wind(grow, clock, 1., "reserve")
        interrupt = share_wind(grow, clock, 1., "interrupt")
        self.assertLess(reserve[0, 0], 1.e-6)
        assert_allclose(reserve[0, 1], .5)
        assert_allclose(interrupt[0], .5, rtol=1.e-6)
        with self.assertRaisesRegex(ValueError, "supply"):
            CloudTail(supply="unknown")

    def test_bow_credits_only_the_successful_capture_impulse(self):
        # Two streams of unit-radius spheres with opposite Mach 3 slips.
        model = Clouds(0., 0., Sizes((1., 2.), (.5, .5)), 1.,
                       f_cool=1., f_mix=1., c_drag=.5, law=CloudTail(bow_shock=True))
        q = np.array([[1., 0., 100., .7]])
        C = np.tile([4.*np.pi*100./3., 0., 0., 0., 1.], (2, 1, 1))
        slip = 3.*np.sqrt(GAMMA*100.)*np.array([[1.], [-1.]])
        C[..., 1] = -C[..., 0]*slip
        inverse = np.array([[.1], [50.]])

        def trial(policy):
            law = replace(model.law, supply=policy)
            return rates(q, C, replace(model, law=law), None, volume=np.array([10.]),
                         fields=lambda s: dict(inv_capture=inverse), retained_mass=C[..., 0])

        raw = trial("unlimited")
        for policy in ("reserve", "interrupt"):
            limited = trial(policy)
            pressure = 100.*np.pi
            expected = np.maximum(.5*pressure*stagnation_excess(9.)-limited.grow*abs(slip), pressure)
            assert_allclose(limited.drag, np.sign(slip)*expected)
            self.assertTrue(np.any(abs(limited.drag)>abs(raw.drag)))
            assert_allclose(limited.loss, raw.loss, rtol=1.e-14)

    def test_occupied_exchange_uses_the_actual_hot_mass(self):
        # Half the full volume is open. One unit of wind mass is available.
        hot = jnp.array([[1., 4., 158., 1.]])
        C = jnp.array([[[4., -8., 258., 0., 1.]]])
        dt = 1.e-9

        def trial(policy):
            model = Clouds(0., 0., 4., 25., c_drag=.5, law=CloudTail(supply=policy))
            _, after, b, _ = cloud_sources.exchange_cells(
                hot, C, jnp.ones(1), jnp.zeros(1), dt, model, cell_volume=jnp.array([2.]),
                temperature=jnp.array([[25.]]), surface=4.*sphere_measure(C),
                retained_mass=C[..., 0]/8., KL=jnp.array([[30., 30.]]), confinement=True,
                fields=lambda s: dict(inv_capture=3.))
            error = b.hot[:, :3]+(after-C).sum(0)[:, :3]
            assert_allclose(error.at[:, 2].add(b.radiation.sum(0)), 0., atol=2.e-13)
            self.assertGreater(float(b.radiation.sum()), 0.)
            self.assertLessEqual(float(b.retained_mass.sum()), .5)
            return b.grow/dt

        raw = trial("unlimited")
        for policy in ("reserve", "interrupt"):
            assert_allclose(trial(policy), raw/(1.+raw/3.), rtol=1.e-7)

    def test_charge_exchange_and_light_follow_the_accepted_rate(self):
        from rincewind.radhydro import capture, interface_cx, matter
        import test_interface_cx as cx
        from test_grain_passage import step

        net = cx.network()
        net.impact[:, 0] = net.alpha[:, 1] = 1.e-12
        net.power[:] = 1.e-22
        net.bands[0, :, 0] = .3*net.power[0]/net.photon[0]
        net.bands[1, :, 1] = .3*net.power[1]/net.photon[1]
        law = CloudTail(supply="interrupt", overlap="chord", cooling_fraction=.98,
                        ratios=rh.MixingRatios.lognormal(.8, 2))
        clouds = Clouds(0., 0., 1.e26, 8.e11, f_cool=.3, law=law)
        medium = rh.Medium(clouds=clouds, implicit=True, slip_heat=1.,
                           interface_light="path", interface_cx=cx.table(),
                           displacement=rh.Displacement(1.e24))
        wind = rh.Wind([.25e19, 1.e19, 2.e19], 1.e19, net, medium=medium)
        start = cx.initial(wind, density=2.e-22)
        s, rate = rh.cloud_rates(wind, start)
        assert_allclose(s.hot_mass, start.U[:, 0])
        free = replace(law, supply="unlimited")
        self.assertLess(rate.grow.sum(), .9*free(s, clouds, None).grow.sum())
        dt = 100.
        end, emitted, _ = step(wind.inputs, wind.options, start, dt)
        assert_allclose(end.medium.cx_growth, rate.grow.T, rtol=1.e-5)
        assert_allclose(wind.transfers(end)["growth"], dt*end.medium.cx_growth.sum())
        band = (end.medium.interface@net.photon).sum()*dt
        self.assertGreater(band, 0.)
        self.assertLessEqual(band, emitted)

        # Check the color as well as the band energy. Failed fast and
        # slow paths would have emitted different spectra.
        def color(shares):
            light, _ = capture.combine(wind.inputs, wind.options, s, shares)
            return light[0, :, 1]/light[0, :, 0]

        expected = color(law.shares(s))
        self.assertGreater(abs(expected/color(free.shares(s))-1.).max(), .01)
        light = end.medium.interface
        assert_allclose(light[:, 1]/light[:, 0], expected, rtol=1.e-5)

        layers = wind.options.medium.layers
        a = matter.phases(wind.grid(end), end.U, end.ions, end.medium, layers, True)
        y = matter.fractions(net, a)
        T = matter.thermal(net, a, y)[1][:, 0]

        def returning(extra):
            return interface_cx.geometry(wind.inputs.medium.interface_cx, net, layers, a, extra, y, T)[2]

        incident = returning(end.medium._replace(cx_growth=0.))
        assert_allclose(returning(end.medium), np.maximum(0., incident-rate.grow.T), rtol=1.e-5)


class OpenChords(unittest.TestCase):
    def test_open_gap_in_a_two_size_population(self):
        # Eight small clouds and one large cloud occupy half the shell.
        # Their projected cross sections sum to 12 pi. Only the small
        # clouds have a tail, with length 2 and head radius 1/2.
        radius = np.array([[1.], [2.]])
        count = np.array([[8.], [1.]])
        shape = np.array([[2.], [1.]])
        retained = np.array([[.125], [1.]])
        volume = 128.*np.pi/3.
        gap = .5*volume/(12.*np.pi)
        open_length = -gap*np.expm1(-2./gap)
        law = CloudTail(overlap="chord", bow_shock=True)
        evaluate = jax.jit(law.capture_area)
        area = evaluate(retained, shape, 9., radius, count, volume)
        # At Mach 3 the bow admits a third of the exposed tail.
        expected = .5*(.5 + open_length/(3.*2.))
        assert_allclose(area[:, 0], [expected, 1.], rtol=1.e-14)
        for scale in (.125, 16.):
            assert_allclose(evaluate(retained, shape, 9., radius, count*scale, volume*scale),
                            area, rtol=1.e-14)

    def test_dilute_and_filled_limits(self):
        # One class in shells of increasing filling.
        f = np.array([1.e-6, .1, .7, .95, 1.])
        radius = np.ones_like(f)
        count = np.ones_like(f)
        volume = (4.*np.pi/3.)/f
        shape = 1.+2./f
        args = (.125, shape, 0., radius, count, volume)
        ray = CloudTail(overlap="ray").capture_area(*args)
        chord = CloudTail(overlap="chord").capture_area(*args)
        # Exclude the unaffected head area when comparing open lengths.
        ratio = (chord-.25)/(ray-.25)
        self.assertTrue(np.all(ratio >= 1.-f-1.e-14))
        self.assertTrue(np.all(ratio <= 1.+1.e-14))
        assert_allclose(chord[-1], .25, rtol=1.e-14)
        with self.assertRaisesRegex(ValueError, "volume"):
            CloudTail(overlap="chord").capture_area(*args[:-1], None)
