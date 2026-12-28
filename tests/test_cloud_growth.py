"""Check area, pressure and radiative capture for a cloud with a tail."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import numpy as np

from rincewind.cloud_laws import CloudTail, stagnation_excess
from rincewind.clouds import Clouds, rates, sphere_measure
from rincewind.physics import GAMMA, Cooling


class CloudGrowth(unittest.TestCase):
    model = Clouds(0., 0., 1., 1., f_cool=1., f_mix=1., law="cloud-tail")

    def test_pressure(self):
        m2 = np.array([0., 1.e-18, .25, 1., 2.25, 9., 100.])
        excess = stagnation_excess(m2)
        self.assertEqual(excess[0], 0.)
        self.assertAlmostEqual(excess[1]/m2[1], GAMMA/2.)
        np.testing.assert_allclose(1.+excess[2:4], (1.+m2[2:4]/3.)**2.5)
        # Rayleigh pitot relation for gamma = 5/3.
        t = m2[3:]
        np.testing.assert_allclose(1.+excess[3:], (4.*t/3.)**2.5*(4./(5.*t-1.))**1.5)

    def test_capture_and_pressure_on_half_radius(self):
        q = np.tile([1., 0., 100., .7], (4, 1))
        q[:, 1] = [-30., 30., 0., 30.]
        C = np.zeros((4, 5))
        C[:, 0] = 4.*np.pi*100./3.
        C[:, 4] = 1.
        retained = C[:, 0]*np.array([1./8., 1./8., 1., 0.])
        table = Cooling.power_law(10., 0., 1.)

        def measure(q, C):
            return rates(q, C, self.model, table, retained_mass=retained,
                         surface=2.*sphere_measure(C))

        r = jax.jit(measure)(q, C)
        peak = 10.+.2*30.**2*10./11.**2
        tau = 2.5*(peak**2-1.)/(2.*100.*10.)
        da = .5/(3.*tau)
        speed = 3.*min(da**.25, da**.5)
        escaped = tau/(tau+100.*.5/30.)
        np.testing.assert_allclose(r.grow[:2], 4.*np.pi*.75*speed)
        np.testing.assert_allclose(r.loss[:2], 4.*np.pi*.25*10.*3.*escaped)
        force = .5*np.pi*.25*100.*stagnation_excess(9./GAMMA)
        np.testing.assert_allclose(r.drag[:2], [-force, force])
        np.testing.assert_array_equal(np.asarray(r[:3])[:, 2:], 0.)

    def test_stirred_comoving_cloud(self):
        q = np.array([[1., 0., 100., 0.]])
        C = np.array([[4.*np.pi*100./3., 0., 0., 0., 1.]])

        def trial(rate):
            return rates(q, C, self.model, None, retained_mass=C[:, 0],
                         fields=lambda s: dict(inv_mix=.1, inv_capture=rate))

        stalled, rapid = trial(0.), trial(1.e16)
        np.testing.assert_allclose(stalled.loss, 4.*np.pi)
        np.testing.assert_array_equal(stalled.grow, 0.)
        np.testing.assert_allclose(rapid.grow, 4.*np.pi*np.sqrt(GAMMA*100.))
        np.testing.assert_array_equal(rapid.drag, 0.)
        self.assertLess(float(rapid.loss[0]), 1.e-15)
        with self.assertRaises(ValueError):
            CloudTail(stretch=-1.)
        with self.assertRaises(ValueError):
            CloudTail(cooling_fraction=0.)

    def test_bow_shock_discounts_only_captured_momentum(self):
        # Unit head radius, three head areas of tail and either sign of slip.
        speed = np.sqrt(GAMMA*100.)
        q = np.tile([1., 0., 100., 0.], (4, 1))
        q[:, 1] = speed*np.array([.5, 3., -3., 3.])
        C = np.tile([4.*np.pi*100./3., 0., 0., 0., 1.], (4, 1))

        def model(bow):
            law = CloudTail(bow_shock=bow)
            return rates(q, C, replace(self.model, law=law, c_drag=.5), None,
                         fields=lambda s: dict(inv_capture=np.array([1.e12, 1.e12, 1.e-6, 0.])),
                         surface=4.*sphere_measure(C), retained_mass=C[:, 0])

        base, trial = model(False), model(True)
        # A Mach 3 shock gives v2/v1 = 1/3. The head stays fully exposed.
        np.testing.assert_allclose(trial.grow, base.grow*np.array([1., .5, .5, 1.]))
        np.testing.assert_allclose(trial.loss, base.loss)
        np.testing.assert_allclose(trial.drag, [base.drag[0], 100.*np.pi,
                                   base.drag[2]-q[2, 1]*trial.grow[2], base.drag[3]])

    def test_lateral_dispersal_needs_coherent_length_and_internal_motion(self):
        from rincewind.cloud_sources import _surface
        from rincewind.clouds import local
        from rincewind.radhydro import Medium

        law = CloudTail(dispersal=1.)
        model = replace(self.model, law=law)
        q = np.tile([1., 2., 100., .7], (4, 1))
        q[2, 1] = 0.
        C = np.tile([100., 0., 0., 0., 1.], (4, 1))
        K = (1.5*C[:, 0]*[1., 1., 4., 0.])[:, None]
        area = sphere_measure(C)
        s = local(q, C, model, None, cloud_K=K, surface=area*np.array([1., 2., 2., 2.]),
                  retained_mass=C[:, 0])
        rate = np.array([0., np.exp(-.5), 2., 0.])/s.radius
        np.testing.assert_allclose(law.shape_decay(s), rate)
        # A completely original cloud has no stretching speed.
        B = _surface(model, s.shape-1., s, C, .4, 0., 0.)
        np.testing.assert_allclose(B/area, 1.+(s.shape-1.)*np.exp(-.4*rate))
        with self.assertRaisesRegex(ValueError, "internal cloud turbulence"):
            Medium(clouds=model)
        with self.assertRaises(ValueError):
            CloudTail(dispersal=-1.)

    def test_last_part_of_the_path(self):
        # Stop near the cutoff only if the requested drop in enthalpy fits.
        q = np.array([[1., 1., 100., 0.]])
        C = np.array([[1., 0., 0., 0., 1.]])
        table = Cooling.power_law(1., 0., 1.05)

        def capture(fraction):
            cl = replace(self.model, law=CloudTail(cooling_fraction=fraction))
            return rates(q, C, cl, table, retained_mass=C[:, 0]).grow[0]

        self.assertEqual(capture(1.), 0.)
        self.assertEqual(capture(.999), 0.)
        self.assertGreater(capture(.99), 0.)

    def test_neighbor_limits_exposed_tail(self):
        # Two sizes in one shell. Only the first has a tail.
        a, b = np.array([[1.], [2.]]), np.array([[4.], [8.]])
        shape = np.array([[2.], [1.]])
        volume = np.array([72.*np.pi])
        for name, tau in (("ray", 1.), ("head", 88./36.)):
            law = CloudTail(overlap=name, bow_shock=True)
            area = jax.jit(law.capture_area)(np.ones_like(a), shape, 9., a, b, volume)
            exposed = (1.-np.exp(-tau))/tau
            np.testing.assert_allclose(area[:, 0], [1.+exposed/3., 1.])
            # Reducing to a single stream and an almost empty shell.
            area = law.capture_area(np.ones(1), shape[0], 1., a[0], b[0], 1.e40)
            np.testing.assert_allclose(area, 2.)
            with self.assertRaisesRegex(ValueError, "volume"):
                law.capture_area(np.ones(1), shape[0], 1., a[0], b[0], None)
        with self.assertRaises(ValueError):
            CloudTail(overlap="all")

    def test_moving_grid_restart(self):
        from rincewind.bubble import bubble

        model = Clouds(.001, .3, 1.e-5, .02, f_cool=1., f_mix=1., law=CloudTail(.5))
        opts = dict(sonic=.1, energy=50., speed=5., n=16, clouds=model)
        run = bubble(**opts, end=.03, frames=3)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"wind"
            bubble(**opts, end=.02, frames=2, checkpoint=path)
            again = bubble(**opts, end=.03, frames=3, checkpoint=path)
        self.assertEqual(Clouds.from_run(run), model)
        for key in ("U", "cold_U", "cloud_surface", "cloud_retained_mass"):
            np.testing.assert_array_equal(run[key], again[key])

    def test_tabulated_cutoff(self):
        from types import SimpleNamespace
        from rincewind import radhydro as rh
        from rincewind.radhydro import capture
        from rincewind.radiation.atoms import K_B

        net = rh.hydrogen()
        net = net._replace(impact=np.zeros_like(net.impact))
        theta = 1.e4*K_B*net.nuclei[0]
        curve = ([1.05e4, 1.e8], [1.e-22, 1.e-22])
        medium = rh.Medium(clouds=replace(self.model, mass=1.e29, temperature=theta))
        wind = rh.Wind([0., 1.e19, 2.e19], 1.e19, net, mode="cie",
                       cie_curve=curve, medium=medium)
        x = np.array([[1., 0., 0.]])
        P = 1.e-10
        s = SimpleNamespace(passive_hot=x, passive_cold=x, pressure=np.array([P]),
                            present=np.array([True]), active=np.array([True]), slip=0.,
                            temperature=theta, rho=P/(100.*theta), temperature_ratio=100.)

        def rate(fraction):
            clouds = replace(medium.clouds, law=CloudTail(cooling_fraction=fraction))
            opt = replace(wind.options, medium=replace(medium, clouds=clouds))
            return capture.fields(wind.inputs, opt, s)["inv_capture"][0]

        self.assertEqual(rate(.999), 0.)
        tau = 2.5*theta**2*(100.-1.09**2)/(2.*P*net.nuclei[0]**2*1.e-22)
        np.testing.assert_allclose(rate(.99)*tau, 1., rtol=1.e-4)

    def test_radiating_wake_restart(self):
        from rincewind import radhydro as rh
        from rincewind.cascade import Cascade
        from rincewind.cloud_internal import CloudTurbulence
        from rincewind.feedback import Wake
        from rincewind.geometry import Flared

        R = 3.e18
        law = CloudTail(bow_shock=True, dispersal=1., overlap="ray")
        clouds = Clouds(1.e18, 2.e6, 1.e29, 7.e11, f_cool=1., f_mix=1., law=law)
        medium = rh.Medium(clouds=clouds, slip_heat=1., layers=2,
                           internal=CloudTurbulence(dispersion=2.e5, capture=1.),
                           turbulence=Cascade(.1, R/10, separate_wakes=True), wake=Wake())
        wind = rh.Wind(np.linspace(0., 2.*R, 7), R, rh.hydrogen(),
                       mass=1.e19, power=1.e34, photons=1.e42, medium=medium,
                       geometry=Flared(R, 2.*R, 1.), tube=4)
        start = wind.initial(.2, 2.e6, 1.e7, clouds=rh.CloudSeed(1.e-26))
        shaped = start._replace(medium=start.medium._replace(
            retained_mass=start.medium.retained_mass/8., surface=2.*start.medium.surface))
        f = wind.phases(shaped)
        checks = rh.cloud_checks(wind, shaped)
        np.testing.assert_allclose(f["cloud_head_radius"], .5*f["cloud_radius"])
        np.testing.assert_allclose(f["cloud_tail_length"], 2.*f["cloud_radius"])
        # Slip is subsonic and the tail provides 2/3 of the raw area.
        tau = 1.5*f["filling"]
        np.testing.assert_allclose(checks["tail_covering"][0], tau)
        np.testing.assert_allclose(f["capture_area"],
                                   f["interface_area"]*(1.-2.*np.expm1(-tau)/tau)/3.)
        np.testing.assert_allclose(checks["tail_radius_ratio"],
                                   f["cloud_tail_length"]/wind.profile(start)["radius"])
        np.testing.assert_allclose(checks["tail_pressure_change"], 0., atol=1.e-13)
        np.testing.assert_allclose(checks["tail_encounters"][0], 27./8.*f["filling"])
        first = wind.advance(start, 1.e9)
        with TemporaryDirectory() as folder:
            file = Path(folder)/"state.npz"
            wind.save(first, file)
            a = wind.advance(wind.resume(file), 2.e9)
            b = wind.advance(first, 2.e9)
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
            np.testing.assert_array_equal(x, y)
        self.assertGreater((a.medium.cold[..., 0] - a.medium.retained_mass).sum(), 0.)
        self.assertGreater(float(wind.transfers(a)["wake"]), 0.)
        residual = wind.residuals(a)
        scale = np.abs(a.initial)+np.abs(a.source)
        np.testing.assert_allclose(residual["energy"]/scale[2], 0., atol=2.e-12)
        np.testing.assert_allclose(residual["mass"]/scale[0], 0., atol=2.e-12)
