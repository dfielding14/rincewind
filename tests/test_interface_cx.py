"""Charge and energy accounting for diffuse oxygen returned by cloud skins."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import expm

from rincewind import radhydro as rh
from rincewind.cascade import Cascade
from rincewind.clouds import Clouds
from rincewind.radiation.atoms import EV, K_B
from test_radhydro_stiff import react


def network():
    """H and O with synthetic thresholds and initially no ambient reactions."""
    shape = (2, 11)
    rates = dict(Z=[1, 8], abundance=[1., .001], atomic_weight=[1., 16.],
                 logT=[1., 9.], energy=[18., 450., 900.], sigma=np.zeros((11, 3)),
                 threshold=[13.6, 0., 14., 35., 55., 77., 114., 138., 739., 871., 0.],
                 impact=np.zeros(shape), recombination=np.zeros(shape))
    return rh.plasma(rates, np.zeros((*shape, 4)))


def table(**options):
    """One line per capture. The q=7 cascade uses some thermal energy."""
    model = rh.InterfaceCX(speed=[5.e7], sigma=[[1.e-15]*3], photons=[np.eye(3)],
                           energy=[12., 561., 654.], cascade=[[100., 735., 836.]],
                           column=2.e15)
    return replace(model, **options)


def wind(net, cx, **options):
    cloud = Clouds(0., 0., 1.e25, 1.e12, f_mix=0., f_cool=0., c_drag=0.)
    medium = rh.Medium(clouds=cloud, implicit=True, layers=2, interface_cx=cx,
                       interface_light=False)
    return rh.Wind([.25e19, 1.e19, 2.e19], 1.e19, net, medium=medium,
                   field_tol=1.e-10, **options)


def initial(w, q=8, density=1.e-24):
    ions = np.zeros(11)
    ions[[1, 2+q]] = 1.
    return w.initial(1., 3.e6, -3.e7, ions=ions, clouds=rh.CloudSeed(density, 2.e7, 1.e4))


class InterfaceTests(unittest.TestCase):
    def step(self, w, start, dt):
        end, error, ok = react(w.inputs, w.options, start, dt)
        self.assertTrue(ok)
        self.assertLessEqual(error, w.options.field_tol)
        residual = w.residuals(end)
        assert_allclose(residual["energy"]/start.initial[2], 0., atol=2.e-13)
        assert_allclose(residual["photons"]/(1.+end.photons.sum(0)), 0., atol=2.e-13)
        return end

    def test_expanding_cloud_compresses_incident_wind_eddies(self):
        net, cx = network(), table(area=.001)
        cloud = Clouds(0., 0., 1.e25, 1.e12, f_mix=0., f_cool=0., c_drag=0.)
        medium = rh.Medium(clouds=cloud, implicit=True, layers=2, interface_cx=cx,
                           interface_light=False, turbulence=Cascade(.1, 1.e18),
                           displacement=rh.Displacement(1.e24), response=1./3.)
        w = rh.Wind([.25e19, 1.e19, 2.e19], 1.e19, net, medium=medium, field_tol=1.e-10)
        ions = np.zeros(11)
        ions[[1, 10]] = 1.
        v, T = 5.e7, 1.e6
        P = (K_B*T*(ions @ (net.weight+net.electrons))+v*v/3.)/net.nuclei[0]
        rho = 2.*P/(K_B*2.e4*net.nuclei.sum())
        seed = rh.CloudSeed(.6*rho, temperature=2.e4, pressure_ratio=2.)
        s = w.initial(1., T, ions=ions, eddies=(v, 1.e18), clouds=seed)
        end = self.step(w, s, .05*rh.cloud_checks(w, s)["response_time"][0, 0])
        q = w.phases(end)
        k = end.medium.KL[:, 0]/q["mass"][:, 0]
        # At zero bulk slip the mean speed is sqrt(8/pi) times the
        # one-dimensional dispersion of the incident oxygen.
        thermal = K_B*q["temperature"][:, 0]/w.inputs.medium.interface_cx.mass
        speed = np.sqrt((8./np.pi)*(thermal+2.*k/3.))
        area = cx.area*np.pi*q["cloud_radius"][0]**2*end.medium.cold[0, :, 4]
        self.assertGreater(k.min()/(.5*v*v), 1.02)
        assert_allclose(q["cx_flux"][:, 0], area*q["density"][:, 0]*speed, rtol=1.e-8)

    def test_dark_passage(self):
        net = network()
        dt = 2.e10
        for column in (0., 2.e12, 2.e15, 1.e19):
            w = wind(net, table(column=column))
            start = initial(w)
            end = self.step(w, start, dt)
            a, b = w.phases(start), w.phases(end)
            assert_allclose(a["elements"], b["elements"], rtol=3.e-15)
            assert_allclose(a["ions"][:, 1], b["ions"][:, 1])  # untouched core
            # Independent generator through the neutral column, then
            # backward Euler for repeated encounters within one timestep.
            for i, mass in enumerate(a["mass"][:, 0]):
                tau = b["cx_column"][i, 0]*1.e-15
                Q = np.diag(np.ones(3), 1)-np.diag([0., 1., 1., 1.])
                P = expm(tau*Q)
                mixing = dt*b["cx_flux"][i, 0]/mass
                z = np.linalg.solve(np.eye(4)+mixing*(np.eye(4)-P), [0., 0., 0., 1.])
                assert_allclose(b["fractions"][i, 0, -4:], z, rtol=2.e-12)
                events = dt*b["cx_captures"][i, 0]
                assert_allclose(events, mass*net.weight[-1]*z[:3].cumsum(), rtol=2.e-12)
                assert_allclose(b["ions"][i, -1, 1]*net.weight[1], events.sum(), rtol=2.e-12)
            totals = w.transfers(end)
            counts = totals["cx_captures"]
            assert_allclose(counts, totals["cx_photons"])
            assert_allclose(end.energy[0], counts @ np.array([100., 735., 836.])*EV)
            assert_allclose(end.photons[1].sum(), counts[1:].sum())
            assert_allclose(end.photons[1] @ net.photon + totals["cx_unresolved"], end.energy[0])
            expected = counts @ (np.array([138., 739., 871.])-13.6-[100., 735., 836.])*EV
            assert_allclose(totals["cx_heat"], expected, rtol=5.e-13)
            actual = end.U[:, 2].sum()-start.U[:, 2].sum()
            actual += end.medium.cold[..., 2].sum()-start.medium.cold[..., 2].sum()
            assert_allclose(actual, expected, atol=1.e-14*start.initial[2])

    def test_illuminated_recycling(self):
        net = network()
        sigma, alpha, power = net.sigma.copy(), net.alpha.copy(), net.power.copy()
        sigma[0, 0], sigma[-2, 2] = 1.e-18, 1.e-19
        alpha[:, -1] = 3.e-11
        power[:, -1] = alpha[:, -1]*871.*EV
        net = net._replace(sigma=sigma, alpha=alpha, power=power)
        cx = table(sigma=[[0., 0., 1.e-13]], column=1.e18, area=100.)
        w = wind(net, cx, background=np.array([1.e8, 0., 1.e11])/(4.*np.pi))
        dt = 1.e10
        start = initial(w)
        end = self.step(w, start, dt)
        b = w.phases(end)
        mass = b["mass"][:, 0]
        k = b["cx_flux"][:, 0]/mass * (-np.expm1(-1.e-13*b["cx_column"][:, 0]))
        up = b["flux"][:, 0, 2]*sigma[-2, 2]
        down = b["ne"][:, 0]*alpha[0, -1]
        bare = (1.+dt*up)/(1.+dt*(down+up+k))
        assert_allclose(b["fractions"][:, 0, -1], bare, rtol=1.e-7)
        count = dt*b["cx_captures"][:, 0, 2]
        incident = mass*net.weight[-1]
        self.assertTrue(np.all(count > incident))
        assert_allclose(count, incident*dt*k*bare, rtol=1.e-7)
        absorption = count+incident*(dt*down*bare+bare-1.)
        assert_allclose(absorption.sum(), end.photons[2, 2], rtol=1.e-8)
        # H absorption and capture drain the same donor population.
        neutral, ionized = b["ions"][:, -1, :2].T*net.weight[0]
        assert_allclose(ionized, count+dt*neutral*b["flux"][:, -1, 0]*sigma[0, 0])

    def test_no_supply(self):
        net = network()
        w = wind(net, table())
        # No high charges, no cloud mass, and all geometric encounters
        # already counted as condensation.
        blocked = initial(w)
        blocked = blocked._replace(medium=blocked.medium._replace(
            cx_growth=blocked.medium.cx_growth+1.e50))
        for start in (initial(w, q=5), initial(w, density=0.), blocked):
            end = self.step(w, start, 1.e10)
            assert_allclose(end.ions, start.ions, rtol=2.e-15)
            assert_allclose(w.transfers(end)["cx_captures"], 0.)
            assert_allclose(end.photons, 0.)

    def test_inputs(self):
        for kw in (dict(area=-1.), dict(column=np.inf), dict(speed=[0.]),
                   dict(sigma=[[1., 2.]]), dict(cascade=[[0., 0., 0.]])):
            with self.assertRaises(ValueError):
                wind(network(), table(**kw))
        with self.assertRaisesRegex(ValueError, "oxygen"):
            wind(rh.hydrogen(), table())
        with self.assertRaisesRegex(ValueError, "implicit"):
            rh.Medium(interface_cx=table())

    def test_inflow_and_checkpoint(self):
        net = network()
        net.sigma[0, 1] = 1.e-19
        bare = np.zeros(11)
        bare[[1, -1]] = 1.
        inward = [1.7e-24, -8.e7, 8.e-10]
        options = dict(reservoir=rh.Reservoir(inward, inward, bare), light_travel=True)
        w = wind(net, table(), **options)
        a = initial(w, q=5)
        b = w.advance(a, 1.e8)
        self.assertEqual(b.steps, 1)
        supplied = -b.boundary[1, 0]*net.weight[-1]
        self.assertGreater(supplied, 0.)
        high = b.ions[:, -3:].sum(0)*net.weight[-1]
        captures = w.transfers(b)["cx_captures"]
        self.assertTrue(np.all(captures > 0.))
        assert_allclose(high[::-1].cumsum()[::-1]+captures, supplied, rtol=5.e-14)
        with TemporaryDirectory() as folder:
            file = Path(folder)/"checkpoint.npz"
            w.save(b, file)
            restored = w.advance(w.resume(file), 3.e8)
            wrong = wind(net, table(energy=[11., 561., 654.]), **options)
            with self.assertRaisesRegex(ValueError, "same solver"):
                wrong.resume(file)
        c = w.advance(b, 3.e8)
        np.testing.assert_array_equal(restored.ions, c.ions)
        np.testing.assert_array_equal(restored.medium.cx_total, c.medium.cx_total)
        total = w.transfers(c)
        assert_allclose(total["cx_photons"][1:].sum(), c.photons[1].sum())
        self.assertGreater(c.photons[2].sum(), 0.)
        self.assertLess(c.photons[2:].sum(), c.photons[1].sum())  # still in flight
        residual = w.residuals(c)
        assert_allclose(residual["energy"]/c.initial[2], 0., atol=2.e-13)
        assert_allclose(residual["photons"]/(1.+c.photons.sum(0)), 0., atol=2.e-13)

    def test_transparent_sightline_without_feedback(self):
        w = wind(network(), table(), self_light=False)
        end = self.step(w, initial(w), 1.e10)
        g = w.grid(end)
        p = w.phases(end)
        groups = w.inputs.medium.interface_cx.groups
        lines = p["cx_photons"].sum(1)
        expected = (np.diff(g.edge)/g.volume) @ lines @ groups/(2.*np.pi)
        assert_allclose(rh.intensity(w, end, [0.])["wind"][0], expected, rtol=1.e-13)
        assert_allclose(end.photons, 0.)
        self.assertGreater(end.energy[0], 0.)

    def test_geometry_and_weights(self):
        from rincewind.radhydro import interface_cx as cx, matter

        net = network()
        grid = table(speed=[1.e7, 4.e7], sigma=[[1.e-15]*3, [3.e-15]*3],
                     photons=[np.eye(3), .5*np.eye(3)], cascade=[[100., 735., 836.]]*2,
                     column=1.e24)
        w = wind(net, grid)
        tab = w.inputs.medium.interface_cx
        partial = cx.interpolate(tab, np.array([2.e7]))
        assert_allclose(partial[0, :, 0], 2.e-15)
        assert_allclose(partial[0, :, 2:]/2.e-15, .625*np.eye(3))
        assert_allclose(cx.mean_speed(0., 1.), np.sqrt(8./np.pi))
        assert_allclose(cx.mean_speed(-1.e8, 1.), 1.e8)
        a = initial(w)
        layers = w.options.medium.layers
        phases = matter.phases(w.grid(a), a.U, a.ions, a.medium, layers)
        y = matter.fractions(net, phases)
        T = matter.thermal(net, phases, y)[1][:, 0]
        v, col, flux = cx.geometry(tab, net, layers, phases, a.medium, y, T)
        skin = w.phases(a)
        area = skin["interface_area"].T
        assert_allclose(col*area, skin["ions"][:, -1:, 0]*net.weight[0])
        assert_allclose(flux, .25*v*skin["density"][:, :1]*area)
        growing = a.medium._replace(cx_growth=flux*np.array([[1.], [3.]]))
        _, half, left = cx.geometry(tab._replace(area=2.), net, layers, phases, growing, y, T)
        assert_allclose(half, col/2.)
        assert_allclose(left, flux*np.array([[1.], [0.]]))

    def test_donor_exhaustion(self):
        # Exaggerated interception and cross section stress the H budget.
        # There are more bare oxygen ions than donating H atoms.
        net = network()
        w = wind(net, table(sigma=[[0., 0., 1.e-8]], area=1.e6, column=1.e20))
        a = initial(w, density=1.e-28)
        dt = 1.e12
        b = w.phases(self.step(w, a, dt))
        left = b["fractions"][:, -1, 0]
        self.assertTrue(np.all((left > 0.) & (left < 1.e-7)))
        events = dt*b["cx_captures"][:, 0, 2]
        assert_allclose(events, b["ions"][:, 0, -2]*net.weight[-2], rtol=2.e-14)
        assert_allclose(events, b["ions"][:, -1, 1]*net.weight[1], rtol=2.e-14)
        assert_allclose(b["fractions"][:, -1, :2].sum(-1), 1., rtol=2.e-15)

    def test_cooling_capture(self):
        net = network()
        w = wind(net, table(sigma=[[0., 1.e-15, 0.]]))
        a = initial(w, q=7)
        b = self.step(w, a, 1.e10)
        q = w.transfers(b)
        self.assertLess(q["cx_heat"], 0.)
        assert_allclose(q["cx_heat"], (739.-13.6-735.)*EV*q["cx_captures"][1])
        self.assertLess(b.U[:, 2].sum(), a.U[:, 2].sum())

    def test_trace_oxygen_under_new_illumination(self):
        net = network()
        net.sigma[-2, 2] = 1.e-19
        cx = table(sigma=[[0., 0., 1.e-15]])
        w = wind(net, cx, enrichment={8: 1.e-10}, photons=[0., 0., 1.e50])
        a = initial(w, q=7)
        # Seed the diffuse phase with the reference-normalized source
        # abundances, including the extremely small oxygen inventory.
        ions = a.ions*w.inputs.enrichment[net.element]
        binding = (ions-a.ions).sum(0) @ net.binding
        a = a._replace(ions=ions, initial=a.initial.at[4].add(binding))
        dt = 1.e10
        b = self.step(w, a, dt)
        r = w.phases(b)
        photo = dt*b.flux[:, 2]*net.sigma[-2, 2]
        prob = -np.expm1(-1.e-15*r["cx_column"][:, 0])
        loss = dt*r["cx_flux"][:, 0]*prob/r["mass"][:, 0]
        assert_allclose(b.ions[:, -1]/a.ions[:, -2], photo/(1.+photo+loss), rtol=1.e-9)
        charged = b.ions[:, -1].sum()*net.weight[-1]+w.transfers(b)["cx_captures"][2]
        assert_allclose(b.photons[2, 2], charged, rtol=2.e-9)
