"""Physical velocity dispersion from capture and numerical bin averaging."""

from dataclasses import dataclass, replace
from functools import partial
from types import SimpleNamespace
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from dust_inputs import plasma
from examples.capture_lobe import lines, lobe
from examples.selective_capture import accrete, exact
from rincewind import dust, radhydro as rh
from rincewind.cloud_laws import CloudTail
from rincewind.cloud_moments import CloudEnsemble
from rincewind.cloud_sources import CP, exchange_cells
from rincewind.clouds import Clouds, Exchange, Sizes
from rincewind.cold_flow import velocity
from rincewind.radhydro import capture, grain_budget, interface
from rincewind.radiation.atoms import K_B


@dataclass(frozen=True)
class Gain:
    stripping: float = 0.
    drag: float = 0.
    retained_mass = True

    def __call__(self, s, model, cooling):
        return Exchange(s.M, self.stripping*s.M, self.drag*s.M*s.slip)


class CaptureTests(unittest.TestCase):
    model = Clouds(0., 0., Sizes([1.], [1.]).resolve_velocity([1.]), 1.,
                   law=Gain(), population="sectional")
    rule = rh.SelectiveCapture(.2, .01)

    def test_setup(self):
        for a, var in ((0., 0.), (1., 0.), (.5, .25), (.1, -.01), (.5, np.nan)):
            with self.assertRaisesRegex(ValueError, "fraction"):
                rh.SelectiveCapture(a, var)
        with self.assertRaisesRegex(ValueError, "velocity bins"):
            rh.Medium(selective_capture=self.rule)
        for cfg in (dict(layers=2), dict(response=1./3.), dict(internal=rh.CloudTurbulence())):
            with self.assertRaisesRegex(ValueError, "one dilute layer"):
                rh.Medium(clouds=self.model, selective_capture=self.rule, **cfg)
        with self.assertRaisesRegex(ValueError, "cooling path"):
            rh.Medium(clouds=self.model, selective_capture=rh.SelectiveCapture.cooling())
        for args in ((2, .5), (5.5, .5), (16, 0.), (16, 1.01)):
            with self.assertRaisesRegex(ValueError, "cooling nodes"):
                rh.SelectiveCapture.cooling(*args)

    def test_three_moments(self):
        y = np.array([1.e-24, 1.e-8, .03, .12, .4])
        for a, var in ((.15, .005), (.8, 0.), (1.e-5, 0.), (.1, .085)):
            lo, hi = rh.SelectiveCapture(a, var).offsets(y)
            self.assertTrue(np.all((lo>0.) & (lo<=y) & (hi>0.) & (hi<1.-y)))
            for i, f in enumerate(y):
                c = CloudEnsemble.uniform(1.-f, 0.)
                q, _ = c.capture(f, 1., a, variance=var)
                assert_allclose(lo[i]*hi[i], q.covariance[-1, -1], rtol=1.e-13)
                assert_allclose(hi[i]-lo[i], q.third[-1, -1, -1]/q.covariance[-1, -1],
                                atol=3.e-15, rtol=1.e-13)

    def test_velocity_resolution(self):
        coarse, error = accrete(2)
        assert_allclose(coarse[:, 1], 0., atol=1.e-14)
        assert_allclose(error, 1., rtol=1.e-13)
        fine, error = accrete(16)
        self.assertLess(error, 2.e-6)
        assert_allclose(fine, exact(), rtol=2.e-5)

    def exchange(self, model, rule):
        # Wind and two ion states. Only the last column carries enthalpy.
        hot = jnp.array([[10., 100., 650., 10., 0., 10., 0.]])
        cold = jnp.zeros((2, 1, 8)).at[0, 0].set(jnp.array([1., 0., CP, 0., 1., 1., 0., CP]))
        emit = lambda s, b: b.radiation[..., None]*jnp.array([.2, .3])
        new, c, b, peak = exchange_cells(
            hot, cold, jnp.ones(1), 0., .02, model, temperature=1., binary=False,
            selective=rule, retained_mass=cold[..., 0], emit=emit)
        self.assertLess(peak, .1)
        expected = hot[:, :4]+cold[..., :4].sum(0)
        got = new[:, :4]+c[..., :4].sum(0)
        got = got.at[:, 2].add(b.radiation.sum(0)+b.projection_loss)
        assert_allclose(got, expected, rtol=1.e-14)
        assert_allclose(c[..., 4].sum(), 1., rtol=1.e-14)
        assert_allclose(new[:, 4:6]+c[..., 5:7].sum(0), [[1., 10.]], rtol=1.e-14)
        assert_allclose(c[..., 5:7].sum(-1), c[..., 0], rtol=1.e-14)
        assert_allclose(b.photons.sum((0, 1)), b.radiation.sum()*np.array([.2, .3]))
        return new, c, b

    def test_shared_donor_and_line_widths(self):
        u, c, b = self.exchange(self.model, self.rule)
        hot, _, shared = self.exchange(self.model, None)
        assert_array_equal(u, hot)
        assert_allclose(b.radiation+b.capture_spread, shared.radiation, rtol=1.e-14)
        self.assertGreater(b.capture_spread.sum(), 0.)
        assert_allclose(b.projection_loss, 0., atol=1.e-29)
        assert_allclose(b.retained_mass, c[..., 5])
        assert_allclose(c[..., 3], c[..., 6])
        seed = CloudEnsemble.uniform(1., 0., (1., 0.))
        expected, _ = seed.capture(b.grow.sum(), 10., self.rule.fraction,
                                   variance=self.rule.variance, labels=(0., 1.))
        v = velocity(c)
        for label, m in ((None, c[..., 0]), (0, b.retained_mass), (1, c[..., 3])):
            mean = np.average(v, weights=m)
            width = np.sqrt(np.average((v-mean)**2, weights=m))
            assert_allclose([m.sum(), mean, width], expected.line(label), rtol=1.e-13)

    def test_stripping_and_reaccretion(self):
        model = replace(self.model, law=Gain(.8, .3))
        u, c, b = self.exchange(model, self.rule)
        hot, shared, ledger = self.exchange(model, None)
        assert_array_equal(u, hot)
        assert_allclose(c[..., 5:7].sum(0), shared[..., 5:7].sum(0), rtol=1.e-14)
        assert_allclose(b.radiation+b.capture_spread, ledger.radiation, rtol=1.e-14)
        self.assertGreater(c[..., 5].sum(), b.retained_mass.sum())
        self.assertLess(b.retained_mass.sum(), 1.)
        self.assertTrue(np.all((b.retained_mass>=0.) & (b.retained_mass<=c[..., 0])))
        self.assertTrue(np.all(c[..., 5:7]>=0.))

    def test_cloud_grains_and_mixed_temperature_light(self):
        # Only the original gas carries grains. Give the mixed gas a
        # constant photon yield to isolate the prompt energy budget.
        net = plasma()
        net = net._replace(impact=net.impact.copy(), alpha=net.alpha.copy())
        net.impact[:, 0], net.alpha[:, 1] = 1.e-13, 1.e-13
        net.power[:, :2] = 1.e-23
        net.bands[:, :2, 1] = .2*net.power[:, :2]/net.photon[1]
        sizes = Sizes([1.e29], [1.]).resolve_velocity([1.e6])
        clouds = replace(self.model, mass=sizes, temperature=8.e11)
        model = rh.Medium(clouds=clouds, dust=dust.mixture(net, sizes=2), selective_capture=self.rule)
        w = rh.Wind([0., 1.e18, 2.e18], 1.e18, net, medium=model)
        s = w.initial(.2, 1.e6, 1.e7, clouds=rh.CloudSeed([[1.e-25], [0.]]))
        step = jax.jit(interface.exchange, static_argnames="opt")
        dt = .02
        u, ions, extra, loss, _, _ = step(w.inputs, w.options, w.grid(s), s.U, s.ions, s.medium, 0., dt)
        after = s._replace(U=u, ions=ions, medium=extra)
        self.assertGreater(w.transfers(after)["capture_spread"], 0.)
        assert_allclose(dt*(extra.interface @ net.photon).sum(), .2*loss, rtol=1.e-13)
        before, q = w.phases(s), w.phases(after)
        self.assertTrue(np.all(q["mass"]>0.))
        assert_allclose(q["elements"]/q["mass"][..., None], 1., rtol=1.e-13)
        for key in ("dust_mass", "grain_count"):
            initial = before[key][:, 1]/before["mass"][:, 1, None]
            assert_allclose(q[key][:, 1:], extra.retained_mass.T[..., None]*initial[:, None])

    def test_grain_passage_in_the_receiving_clouds(self):
        net = plasma()
        net = net._replace(impact=net.impact.copy(), alpha=net.alpha.copy())
        net.impact[:, 0], net.alpha[:, 1] = 1.e-12, 1.e-12
        net.power[:] = 1.e-22
        net.bands[..., 0] = .3*net.power/net.photon[0]
        ions = (net.electrons == 0.).astype(float)
        ions[:2] = .5
        sizes = Sizes([1.e33], [1.]).resolve_velocity([1.e7])
        clouds = Clouds(0., 0., sizes, 1.e12, law=CloudTail(cooling_fraction=.98),
                        population="sectional", f_cool=.15, f_mix=.015)
        model = rh.Medium(clouds=clouds, cloud_ions=tuple(ions), slip_heat=.8, interface_light="path",
                          dust=dust.mixture(net, sizes=2), ambient_dust=.3, capture_dust=True,
                          selective_capture=rh.SelectiveCapture(.5))
        w = rh.Wind([0., 1.e18, 2.e18], 1.e18, net, medium=model)
        step = jax.jit(interface.exchange, static_argnames="opt")

        def solve(s, dt, opt=w.options):
            u, i, extra, light, error, _ = step(w.inputs, opt, w.grid(s), s.U, s.ions, s.medium, 0., dt)
            self.assertLess(error, 1.)
            now = s._replace(U=u, ions=i, medium=extra)
            q, t = w.phases(now), w.transfers(now)
            self.assertGreater(t["capture_spread"], 0.)
            self.assertTrue(np.all(t["dust_capture_eroded"]>0.))
            assert_allclose(q["elements"], np.broadcast_to(q["mass"][..., None], q["elements"].shape),
                            rtol=2.e-13)
            assert_allclose(grain_budget.residual(w.inputs, extra)/t["dust_initial"], 0., atol=2.e-13)
            assert_allclose((extra.interface @ net.photon).sum()*dt, .3*light, rtol=1.e-13)
            return q, t

        seed = rh.CloudSeed([[1.e-22], [0.]], [[0.], [2.e7]], 1.e4)
        s = w.initial(100., 1.e7, 6.e7, ions=ions, clouds=seed)
        old = w.phases(s)
        resident = old["dust_mass"][:, 1].sum()/old["mass"][:, 1].sum()
        # As dt -> 0, each successful event delivers one gram of wind
        # to one gram of cloud. The reference path requests more cold
        # material than this. The paired cap exposes just one gram.
        ratios = []
        for dt in (1.e10, 5.e9, 2.5e9):
            q, t = solve(s, dt)
            ratios.append(t["dust_capture_processed"][1].sum()/(resident*t["growth"]))
        assert_allclose(ratios[-1], 1., rtol=.01)
        assert_allclose(np.diff(ratios)[1]/np.diff(ratios)[0], .5, atol=.05)
        hot = t["dust_received"][1].sum()/t["growth"]
        R = q["cloud_retained_mass"].T
        expected = resident*R + hot*(q["mass"][:, 1:]-R)
        erosion = expected-q["dust_mass"][:, 1:].sum(-1)
        self.assertGreater(erosion[:, 1].sum(), .99*erosion.sum())
        assert_allclose(erosion.sum(), t["dust_capture_eroded"].sum(), rtol=1.e-9)

        inferred = replace(w.options.medium, selective_capture=rh.SelectiveCapture.cooling(8))
        _, t = solve(s, 1.e9, replace(w.options, medium=inferred))
        self.assertEqual(t["capture_unsampled"], 0.)

        # The fast stream dissolves and immediately receives a new
        # cohort from the slow stream. Its own ash returns to the gas.
        s = w.initial(100., 1.e7, 6.e7, ions=ions, clouds=replace(seed, density=1.e-22))
        c = s.medium.cold.at[1, :, 4].multiply(110.)
        q, t = solve(s._replace(medium=s.medium._replace(cold=c)), 1.e9)
        self.assertGreater(t["dissolved"], 0.)
        self.assertTrue(np.all(q["mass"]>0.))

    def test_no_supported_paths_and_vanishing_slip(self):
        rule = partial(rh.SelectiveCapture.cooling(), window=lambda s, gain: (0., 0.))
        _, c, b = self.exchange(self.model, rule)
        assert_allclose(b.capture_unsampled, b.grow)
        assert_array_equal(b.capture_spread, 0.)
        assert_array_equal(c[1], 0.)
        _, c, b = self.exchange(replace(self.model, law=Gain(.8)), rule)
        assert_allclose(b.capture_unsampled.sum(), (c[..., 0]-b.retained_mass).sum())
        self.assertLess(b.capture_unsampled.sum(), b.grow.sum())
        # Keep the mass gain fixed and reduce both initial velocities.
        v = jnp.array([0., 1.e-20, 1.e-10])
        u = jnp.tile(jnp.array([10., 0., 150., 10., 0.]), (3, 1))
        u = u.at[:, 1].set(10.*v).at[:, 2].add(5.*v**2)
        seed = jnp.tile(jnp.array([1., 0., CP, 0., 1., CP]), (3, 1))
        seed = seed.at[:, 1].set(-v).at[:, 2].add(.5*v**2)
        cold = jnp.stack((seed, jnp.zeros_like(seed)))
        _, _, b, _ = exchange_cells(u, cold, jnp.ones(3), 0., .02, self.model, temperature=1.,
                                     binary=False, selective=self.rule, retained_mass=cold[..., 0])
        self.assertEqual(b.capture_spread[0, 0], 0.)
        assert_allclose(b.capture_spread[0, 1]/b.capture_spread[0, 2], 1.e-20, rtol=1.e-13)

    def test_quadrature_of_survival_probability(self):
        rule = rh.SelectiveCapture.cooling(64)
        a, b = capture._moments(rule, lambda x: jnp.array([0., 1.e4+(x/.01)**2, jnp.inf]))
        # Uniform, a narrow half-Gaussian and no supported blend.
        assert_allclose(a, [.25, .01/np.sqrt(np.pi), 0.], rtol=2.e-10)
        assert_allclose(b, [.25/3., .01**2/2., 0.], rtol=2.e-10)

    def test_isobaric_time_to_the_cold_cutoff(self):
        net = rh.hydrogen()
        net = net._replace(impact=np.zeros_like(net.impact))
        rule = rh.SelectiveCapture.cooling(24)
        clouds = replace(self.model, law="cloud-tail")
        model = rh.Medium(clouds=clouds, selective_capture=rule, slip_heat=1.)
        L, P = 1.e-22, 1.e-10
        w = rh.Wind([0., 1.e18, 2.e18], 1.e18, net, medium=model, mode="cie",
                    cie_curve=([1.e4, 1.e9], [L, L]))
        c = K_B*net.nuclei[0]*1.e4
        m = jnp.ones(2)
        T = jnp.array([c, .999*c])
        ions = jnp.array([[1., 0., 0.]]*2)
        s = SimpleNamespace(M=m, present=m>0., active=m>0., slip=1.e7*m,
                            radius=1.e17*m, retained=m/8., chi=100.*m, pressure=P*m,
                            temperature=T, rho=P/(100.*c), temperature_ratio=100.*c/T,
                            passive_hot=ions, passive_cold=ions)
        a, b = capture.window(w.inputs, w.options, s, m)
        # At constant Lambda the isobaric cooling time is quadratic in
        # the initial P/rho. The second cloud lies below the curve cutoff.
        x = (np.arange(10000)+.5)*.5/10000
        initial = c*(1.+99.*x)+.5*x*(1.-x)*1.e14/CP
        tau = CP*(initial**2-c**2)/(2.*P*net.nuclei[0]**2*L)
        survival = np.exp(-tau/(.5*1.e17*11./1.e7))
        assert_allclose(a, [np.average(x, weights=survival), 0.], rtol=1.e-4)
        assert_allclose(b, [np.average(x*x, weights=survival), 0.], rtol=1.e-4)
        # With no relative motion, every finite path survives.
        s.slip = jnp.zeros(2)
        a, b = capture.window(w.inputs, w.options, s, m)
        assert_allclose(a, [.25, 0.], rtol=1.e-13)
        assert_allclose(b, [.25/3., 0.], rtol=1.e-13)

    def test_geometry_scaling(self):
        # Shell integrals can cover one steradian or the whole sphere.
        volume = jnp.array([1., 4.*np.pi])
        hot = volume[:, None]*jnp.array([10., 100., 650., 10., 0.])
        seed = volume[:, None]*jnp.array([1., 0., CP, 0., 1., CP])
        cold = jnp.stack((seed, jnp.zeros_like(seed)))
        new, c, b, _ = exchange_cells(hot, cold, volume, 0., .02, self.model, temperature=1.,
                                       binary=False, selective=self.rule, retained_mass=cold[..., 0])
        assert_allclose(new[1], 4.*np.pi*new[0], rtol=1.e-14)
        for value in (c, b.retained_mass, b.radiation, b.capture_spread):
            assert_allclose(value[:, 1], 4.*np.pi*value[:, 0], rtol=1.e-14)

    def test_pooling_can_restart_a_stopped_stream(self):
        # Growth stops when the wind cools to the warm cloud temperature.
        # Rapidly moving material from the colder stream cools that bin.
        sizes = Sizes([1.], [1.]).resolve_velocity([.15])
        model = replace(self.model, mass=sizes)
        u = jnp.array([[1., 1., 2., 1., 0.]])
        T = jnp.array([.1, .999999])
        v = jnp.array([0., .3])
        M = jnp.array([1.e-5, .01])
        c = jnp.column_stack((M, M*v, M*(CP*T+.5*v*v), 0.*M, M, M*CP*T))
        c = c[:, None]
        hot, after, b, peak = exchange_cells(u, c, jnp.ones(1), 0., .02, model, binary=False,
                                              temperature=T[:, None], retained_mass=M[:, None],
                                              selective=rh.SelectiveCapture(.2))
        self.assertLess(peak, .1)
        self.assertTrue(np.all(b.grow>0.))
        lost = b.radiation.sum()+b.projection_loss.sum()
        assert_allclose(hot[0, 2]+after[..., 2].sum()+lost, u[0, 2]+c[..., 2].sum(), rtol=1.e-14)

    def test_ion_columns_in_a_flared_lobe(self):
        cases = []
        for photons in (0., 1.e46):
            w, s = lobe(8, photons)
            t = w.transfers(s)
            self.assertGreater(t["capture_spread"], 0.)
            self.assertLess(t["projection_loss"]/t["capture_spread"], 1.e-3)
            m, tracer = s.medium.cold[..., 0], s.medium.cold[..., 3]
            R = s.medium.retained_mass
            self.assertTrue(np.all((R>=0.) & (R+tracer<=m*(1.+1.e-13))))
            self.assertGreater((m-R-tracer).sum(), 0.)  # Captured atmosphere
            r = w.residuals(s)
            scale = np.abs(s.initial)+np.abs(s.source)
            for i, key in enumerate(("mass", "momentum", "energy", "wind")):
                assert_allclose(r[key]/scale[i], 0., atol=1.e-12)
            assert_allclose(r["photons"]/(1.+s.photons.sum(0)), 0., atol=1.e-12)
            column = rh.columns(w, s, [[0., 0.]], view=rh.CircularLobe(0.), by_phase=True)
            case = np.array(list(lines(w, s)))
            assert_allclose(case[:, 0], column[0, 1:].sum(0), rtol=1.e-14)
            cases.append(case)
        dim, bright = cases
        self.assertGreater(bright[1, 0], 10.*dim[1, 0])  # Larger H II column
        self.assertGreater(dim[1, 1], 3.*bright[1, 1])   # Faster H II

    def test_cooling_inferred_cloud_speeds(self):
        w, s = lobe(16, 0., nodes=32, span=40.)
        neutral, ionized = lines(w, s)
        self.assertGreater(ionized[1], 2.*neutral[1])
        self.assertGreater(ionized[2], 4.)
        t = w.transfers(s)
        self.assertEqual(t["capture_unsampled"], 0.)
        self.assertLess(t["projection_loss"]/t["capture_spread"], .001)
        assert_allclose(w.residuals(s)["energy"]/s.initial[2], 0., atol=1.e-12)
