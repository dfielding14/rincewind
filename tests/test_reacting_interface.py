"""A reacting interface transfers ions and accounts for their binding energy."""

from dataclasses import replace
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from dust_inputs import plasma
from rincewind import dust
from rincewind.cascade import Cascade
from rincewind.cloud_laws import CloudTail, MixingParcel
from rincewind.clouds import Clouds, Sizes
from rincewind.radhydro import CloudSeed, CloudTurbulence, Medium, Molecular, Wind, hydrogen
from rincewind.radhydro import capture, interface, matter, parcel, reacting


class ReactingInterface(unittest.TestCase):
    def test_one_photon_per_recombination(self):
        net = hydrogen([13.6, 15.])
        N = net.nuclei[0]
        h, P, alpha = 1.e13, 1.e-10, 1.e-12
        net.impact[:] = net.power[:] = net.bands[:] = 0.
        net.alpha[:, 1] = alpha
        net.power[:, 1] = alpha*(net.binding[1]+.5*h)/N
        net.bands[:, 1, 0] = alpha
        r = .25     # surviving H+ fraction
        stop = .5*h*(1.+r)
        exact = .5*h*(1./r-1.-np.log(r))/(2.5*P*N*alpha)
        errors = []
        for change in (.04, .02):
            path = reacting.follow(net, P, np.array([0., 1.]), h, stop, change=change, stages=(1, 0))
            assert_allclose(path.ions, [1.-r, r], rtol=1.e-13)
            assert_allclose(path.photons, N*(1.-r), rtol=1.e-13)
            assert_allclose(path.emitted, h-stop+(1.-r)*net.binding[1], rtol=1.e-13)
            errors.append(abs(path.time/exact-1.))
        self.assertLess(errors[1], .5*errors[0])
        self.assertLess(errors[1], .003)
        e = path.exposure
        assert_allclose(e.time.sum(), path.time)
        assert_allclose(e.pairs[:, 0]@net.bands[:, 1], path.photons)
        assert_allclose(e.number.sum(-1), N*e.time, rtol=1.e-13)
        ionized = .5*h*(1.-r-np.log(r))/(2.5*P*alpha)
        assert_allclose(e.number[:, 0].sum(), ionized, rtol=.003)
        assert_allclose(e.volume.sum(), .5*h*(exact+ionized/N)/(2.5*P), rtol=.003)

    def test_against_dark_bdf_and_zero_electron_stall(self):
        net = hydrogen([13.6, 54.4, 300.])
        P = 1.e-9
        for fraction in (.03, 1.e-8):
            x = np.array([1.-fraction, fraction])
            h = parcel.follow(net, P, (3.e5, x), target=1.5e4, limit=1.e14, tol=1.e-9)
            self.assertTrue(h["hit"])
            path = reacting.follow(net, P, np.stack([x, [1., 0.]]),
                                   h["enthalpy"][0], h["enthalpy"][-1], change=.025)
            assert_allclose(path.time[0], h["time"][-1], rtol=.01)
            assert_allclose(path.ions[0], h["ions"][-1], atol=.001)
            assert_allclose(path.photons[0], parcel.spectrum(net, h), rtol=.02)
            assert_allclose(path.enthalpy[1], h["enthalpy"][0])
            assert_allclose(path.photons[1], 0.)

    def test_neutral_cooling_alongside_a_stalled_ionized_parcel(self):
        net = hydrogen()
        net.impact[:] = net.alpha[:] = net.power[:] = net.bands[:] = 0.
        L, P, h = 1.e-24, 1.e-10, 1.e13
        lines = np.array([0]), np.array([0]), np.full((len(net.logT), 1), L)
        net = net._replace(neutral_lines=lines)
        path = reacting.follow(net, P, np.eye(2), h, h/2., change=.01)
        assert_allclose(path.ions, np.eye(2))
        assert_allclose(path.enthalpy, [h/2., h])
        assert_allclose(path.time, [.75*h**2/(5.*P*net.nuclei[0]**2*L), 0.], rtol=3.e-4)
        np.testing.assert_array_equal(path.reached(np.nextafter(h/2., 0.)), [True, False])
        self.assertFalse(path.reached(.499999*h).any())

    def test_many_distinct_capture_endpoints_under_jit(self):
        net = hydrogen()
        L, P = 1.e-24, 1.e-10
        net.impact[:] = net.alpha[:] = 0.
        net.power[:] = L
        law = CloudTail(cooling_fraction=.98)

        @jax.jit
        def rate(top, bottom):
            mixed = jnp.broadcast_to(jnp.array([0., 1.]), (*top.shape, 2))
            stop = capture.goal(law, top, bottom)
            path = reacting.follow(net, P, mixed, top, stop, change=.02, light=False)
            return jnp.where(path.reached(stop), 1./path.time, 0.)

        top = np.geomspace(3.e13, 1.4e14, 67)[:, None]*np.linspace(.7, 1., 4)
        bottom = np.geomspace(1.3e12, 6.e12, len(top))[:, None]
        # Fully ionized hydrogen with constant loss coefficient at fixed P.
        time = (top**2-capture.goal(law, top, bottom)**2)/(5.*P*net.nuclei[0]**2*L)
        assert_allclose(rate(top, bottom)*time, 1., rtol=.001)

    def test_surviving_skin_and_dust_conserve_elements_and_energy(self):
        self.check_inventory(CloudTail(cooling_fraction=.98))

    def test_postshock_mixtures_share_ions_and_grains(self):
        from rincewind.cloud_ratios import MixingRatios
        self.check_inventory(CloudTail(cooling_fraction=.98, postshock=True,
                                       ratios=MixingRatios.lognormal(1.3, 4)))

    def test_oblique_shocks_and_ions_share_the_grain_budget(self):
        self.check_inventory(CloudTail(cooling_fraction=.98, postshock=True,
                                       annuli=3, shock_pressure=True))

    def check_inventory(self, law):
        net = plasma()
        net = net._replace(alpha=net.alpha.copy())
        x = (net.electrons == 0.).astype(float)
        x[:2] = .9, .1
        net.impact[:, 0] = 1.e-8
        net.alpha[:, 1] = 1.e-12
        net.power[:] = 1.e-22
        net.bands[..., 0] = .3*net.power/net.photon[0]
        sizes = Sizes([1.e28, 1.e30], [.5, .5])
        clouds = Clouds(0., 0., sizes, 8.e11, law=law)
        model = Medium(clouds=clouds, cloud_ions=tuple(x), dust=dust.mixture(net, sizes=4),
                       ambient_dust=.3, layers=2, exchange_depth=.25, capture_dust=True,
                       internal=CloudTurbulence(1.e5, capture=1.), turbulence=Cascade(),
                       capture_eddy_heat=1., slip_heat=1., interface_light="path", capture_nei=.06)
        w = Wind([0., 1.e18, 2.e18], 1.e18, net, medium=model)
        s = w.initial(1., 1.e6, 6.e7, ions=x, clouds=CloudSeed(1.e-24, temperature=1.e4),
                      eddies=(2.e7, 1.e17))
        step = jax.jit(interface.exchange, static_argnames="opt")
        dt = 1.e7
        U, ions, m, loss, peak, _ = step(w.inputs, w.options, w.grid(s), s.U,
                                         s.ions, s.medium, 0., dt)
        end = s._replace(U=U, ions=ions, medium=m)
        b = w.transfers(end)
        self.assertGreater(b["growth"], 0.)
        # The resident inventory here limits the mixture throughput.
        sampled = b["growth"]-b["capture_unsampled"]
        self.assertGreater(sampled, 0.)
        if law.shock_pressure:
            # Shorter residence lets the same skin process more gas.
            self.assertGreater(sampled, .1*b["growth"])
            self.assertLess(sampled, b["growth"])
        else:
            self.assertLess(sampled, .1*b["growth"])
        self.assertGreater(b["dust_capture_eroded"].sum(), 0.)
        self.assertLess(peak, 1.)
        # Many of the swept cold H atoms return as H+, storing binding energy.
        def population(q):
            cold = matter.layers(q.medium.cold[..., 5:], model.layers)[..., :len(net.weight)]
            return q.ions.sum(0)+cold.sum((0, 1, 2))
        self.assertGreater(population(end)[1]-population(s)[1], sampled)
        for key in ("mass", "elements"):
            assert_allclose(w.phases(end)[key].sum((0, 1)), w.phases(s)[key].sum((0, 1)), rtol=1.e-13)
        assert_allclose(w.residuals(end)["energy"], -loss, rtol=1.e-7)
        assert_allclose(dt*m.interface.sum(0)[0]*net.photon[0], .3*loss, rtol=1.e-10)

    def test_illumination_of_a_capturing_cloud(self):
        net = hydrogen([13.6, 54.4, 500.])
        clouds = Clouds(0., 0., 1.e28, 8.e11, law=CloudTail(cooling_fraction=.98))
        medium = Medium(clouds=clouds, slip_heat=1., interface_light="path", capture_nei=.04)
        w = Wind([0., 1.e18, 2.e18], 1.e18, net, medium=medium)
        s = w.initial(1., 1.e6, 5.e7, ions=[0., 1.], clouds=CloudSeed(1.e-25, temperature=1.e4))
        end = w.advance(s, 2.e8)
        self.assertGreater(w.transfers(end)["growth"], 0.)
        self.assertTrue(np.all(end.medium.interface > 0.))
        self.assertTrue(np.all(end.photons[2] > 0.))
        error = w.residuals(end)
        assert_allclose(error["energy"]/s.initial[2], 0., atol=1.e-12)
        assert_allclose(error["photons"]/end.photons[1], 0., atol=1.e-12)

    def test_configuration(self):
        clouds = Clouds(0., 0., 1.e28, 8.e11, law=CloudTail())
        m = Medium(clouds=clouds, slip_heat=1., interface_light="path", capture_nei=.06)
        for kw in (dict(interface_light=True), dict(slip_heat=.5), dict(capture_nei=-.1),
                   dict(molecular=Molecular(), implicit=True),
                   dict(turbulence=Cascade()), dict(clouds=replace(clouds, law=MixingParcel(cooling_path=True)))):
            with self.assertRaisesRegex(ValueError, "capture_nei"):
                replace(m, **kw)
        with self.assertRaisesRegex(ValueError, "capture_nei"):
            Wind([0., 1.e18, 2.e18], 1.e18, hydrogen(), medium=m, mode="cie")
