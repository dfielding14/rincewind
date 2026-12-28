"""Checks of radiation in an open lobe, including transmission between disks."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import quad

from rincewind.geometry import Flared, Fluted, Tabulated
from rincewind.radhydro import Wind, gas, hydrogen, rays, tube


class OpenLobe(unittest.TestCase):
    def test_radiative_balance_and_reciprocity(self):
        law = Tabulated(1., (1., 2., 3., 4.), (3., 1., 5., 2.))
        g = gas.grid(np.r_[.1, 1., 2., 2.00001, 3., 4.], law.R, geometry=law)
        p = tube.geometry(g.edge, g.area, g.volume, radius=law.R, faces=g.edge[2:-1])
        sky = np.array([.8, .3])
        k = np.random.default_rng(12).uniform(0., 10., (len(g.volume), 2))
        equilibrium = 4*np.pi*g.volume[:, None]*sky
        for opacity in (k, k*0):
            light, incoming = tube.transport(p, opacity, opacity*equilibrium, sky)
            assert_allclose(light.path, equilibrium, rtol=2.e-12)
            assert_allclose(light.radial/equilibrium, 0., atol=1.e-13)
            assert_allclose(light.escaped, incoming, rtol=2.e-13)

        # An asymmetric absorber feels local forces, but a ray and its
        # reverse intercept the same dose of isotropic background.
        light, incoming = tube.transport(p, k, k*0, sky)
        assert_allclose(light.boundary[3:]/incoming, 0., atol=1.e-13)
        self.assertGreater(abs(light.radial).max(), .01)
        assert_allclose((k*light.path).sum(0) + light.escaped, incoming, rtol=2.e-13)

    def test_lambertian_disk_through_many_cells(self):
        # Optically thick gas provides unit radiance at the source disk.
        # Forgetting which rays see that disk grossly overestimates the
        # share reaching the far cap of the transparent cylinder.
        h = 200.
        z = np.r_[0., np.linspace(1., 1+h, 101)]
        area = np.full_like(z, np.pi)
        v = np.pi*np.diff(z)
        k = np.zeros((len(v), 1))
        k[0] = 1.e6
        p = tube.geometry(z, area, v, 32, radius=1.)
        assert_allclose(2*p.weight @ np.array([p.mu**i for i in range(3)]).T,
                        [1., .5, 1/3], rtol=2.e-14)
        light, _ = tube.transport(p, k, 4*np.pi*k*v[:, None], np.zeros(1))
        q = 2+(z[1:]-1.)**2
        exact = 2/(q+np.sqrt(q*q-4))
        assert_allclose(light.boundary[1]/np.pi**2, exact[-1], rtol=.0001)
        assert_allclose(4/np.pi*p.cap[1:, :, 0] @ p.weight, exact, rtol=.035)
        # Both end disks and the full cylinder wall see unit background.
        _, incoming = tube.transport(p, k, k*0, np.ones(1))
        assert_allclose(incoming, 2*np.pi**2*(h+2), rtol=1.e-8)

    def test_alternating_throats(self):
        # Light from the wide first face must pass through BOTH narrow
        # disks. For some inclinations each admits light but they share
        # no rays. Pairwise transmission to the source alone misses this.
        z = np.arange(1., 5.)
        r = np.array([2., .2, 2., .2])
        v = np.pi*(r[:-1]**2 + r[:-1]*r[1:] + r[1:]**2)/3
        p = tube.geometry(z, np.pi*r*r, v, radius=z[0], faces=z[1:3])
        t = np.minimum(1., np.sqrt(1-p.mu**2)/(.2*p.mu))
        lens = 2*.2**2*(np.arccos(t)-t*np.sqrt(1-t*t))
        assert_allclose(p.cap[-1, :, 0], p.mu*lens, atol=1.e-13)
        self.assertTrue(np.all(p.through <= np.minimum(p.cap[1:], p.cap[:-1])))

        # Roundoff from a much larger disk must not inflate a tiny aperture.
        r[[0, 2]] *= 1.e6
        area = np.pi*r*r
        v = np.pi*(r[:-1]**2 + r[:-1]*r[1:] + r[1:]**2)/3
        p = tube.geometry(z, area, v, radius=z[0], faces=z[1:3])
        assert_allclose(p.cap.sum(-1), area[:, None]*p.mu, rtol=1.e-14)

    def test_extended_source(self):
        # A glowing transparent cylinder, radius and height both one.
        # Integrate cos(theta)/(4 pi r²) between source and receiver.
        # Integrating over source height leaves just transverse separation d.
        def pairs(d):
            area = 2*np.arccos(d/2)-.5*d*np.sqrt(4-d*d)
            return d*area*(1/np.hypot(1., d)-1/np.hypot(2., d))
        exact = quad(pairs, 0., 2.)[0]/(2*np.pi)
        z = np.linspace(0., 2., 65)
        source = np.where(z[1:] <= 1., 1/32, 0.)[:, None]
        errors = []
        for marks in (None, np.arange(1, 8)/8):
            p = tube.geometry(z, np.full_like(z, np.pi), np.pi*np.diff(z),
                              32, radius=1., faces=marks)
            light, _ = tube.transport(p, 0*source, source, np.zeros(1))
            errors.append(abs(light.boundary[1, 0]/exact-1))
        self.assertGreater(errors[0], .25)
        self.assertLess(errors[1], .005)

    def test_mark_a_distant_emitting_layer(self):
        # A thin transparent layer at z=6 in a unit-radius cylinder.
        # Integrate cos(theta)/distance² from its center to the open end.
        z = np.r_[0., .5, .75, np.linspace(1., 6., 17), np.linspace(6.0001, 26.0001, 129)]
        h = 20.00005
        def pairs(d):
            area = 2*np.arccos(d/2)-.5*d*np.sqrt(4-d*d)
            return d*area*h/np.hypot(h, d)**3
        exact = quad(pairs, 0., 2., epsabs=1.e-13)[0]/(2*np.pi)
        source = 1.*(z[:-1, None] == 6.)
        marks = tube.emission_faces(z, source, 1.)
        for faces in ([.5, .75], [.5, .75, *marks]):
            p = tube.geometry(z, np.full_like(z, np.pi), np.pi*np.diff(z),
                              32, radius=1., faces=np.array(faces))
            light, _ = tube.transport(p, 0*source, source, np.zeros(1))
            ratio = light.boundary[1, 0]/exact
            if len(faces) == 2:
                self.assertGreater(ratio, 3.)
            else:
                assert_allclose(ratio, 1., rtol=.01)

    def test_second_mark_for_a_faint_layer(self):
        z = np.arange(16.)
        q = np.zeros((15, 2))
        q[[0, 4, 5], 0] = [100., 49., 48.]
        q[11, 1] = 3.
        assert_array_equal(tube.emission_faces(z, q, 1., count=1), [6.])
        assert_array_equal(tube.emission_faces(z, q, 1.), [6., 12.])
        assert_array_equal(tube.emission_faces(z, q*0, 1.), [])

    def test_median_and_outer_edge_of_each_emitting_region(self):
        z = np.arange(20.)
        q = np.zeros(19)
        q[3:7] = 1.
        q[14:17] = [.5, .25, .25]
        q[-1] = 100.   # The end cap cannot add a new family of rays.
        marks = tube.emission_faces(z, q, 1., quantiles=(.5, .95, 1.))
        assert_array_equal(marks, [5., 7., 15., 17.])
        for bad in (0., 1.1, [], [np.nan]):
            with self.assertRaises(ValueError):
                tube.emission_faces(z, q, 1., quantiles=bad)

    def test_absorption_escapes_and_restart(self):
        R = 1.e18
        law = Flared(R, 5*R, omega=np.pi)
        net = hydrogen([14., 22., 30.])
        # The source straddles a cell. A screen absorbs in only one band.
        screen = np.tile([0., 1/R], (8, 1))
        for extra in (dict(screen=screen), dict(material_face=4, material_cells=1,
                                                tube_faces=[.5*R, .75*R, 2.*R])):
            w = Wind(np.linspace(0., 3*R, 9), R, net, geometry=law, tube=8,
                     photons=[1.e48, 2.e47], background=1.e4, **extra)
            s = w.initial(10., 1.e4, velocity=1.e6, ions=[.95, .05])
            end = w.advance(s, 1.e7)
            with TemporaryDirectory() as d:
                path = Path(d)/"wind.npz"
                w.save(end, path)
                for a, b in zip(jax.tree.leaves(w.resume(path)), jax.tree.leaves(end)):
                    assert_array_equal(a, b)
                with np.load(path) as data:
                    fields = dict(data)
                del fields["light_boundary"]
                np.savez(path, **fields)
                with self.assertRaisesRegex(ValueError, "budget"):
                    w.resume(path)
            r = w.residuals(end)
            scale = end.photons[:2].sum(0)
            assert_allclose(r["photons"]/scale, 0., atol=2.e-12)
            assert_allclose(r["light_momentum"]/(scale*net.photon/rays.C), 0., atol=2.e-12)
            assert_allclose(r["energy"]/s.initial[2], 0., atol=2.e-12)
            assert_allclose(r["momentum"]/s.initial[1], 0., atol=2.e-12)
            assert_allclose(r["mass"]/s.initial[0], 0., atol=2.e-12)
            lower, upper, side, _, absorbed = end.light_boundary
            assert_array_equal(lower, 0.)
            self.assertTrue(np.all((upper > 0.) & (side > upper)))
            assert_allclose(lower+upper+side, end.photons[3], rtol=2.e-12)
            if "screen" in extra:
                self.assertGreater(end.shielded[1], 0.)
            else:
                self.assertGreater(end.contact_radius, s.contact_radius)
                assert_allclose(end.energy[2], absorbed @ (net.photon/rays.C), rtol=2.e-12)

    def test_geometry_requires_explicit_radiation_model(self):
        args = ([0., 1., 3.], 1., hydrogen())
        law = Flared(1., 2.)
        with self.assertRaisesRegex(ValueError, "geometry"):
            Wind(*args, tube=16)
        for options in ({}, dict(tube=2), dict(tube=2.5), dict(tube=8, annuli=8),
                        dict(tube=8, tube_faces=[4.])):
            with self.assertRaises(ValueError):
                Wind(*args, geometry=law, **options)
        with self.assertRaisesRegex(ValueError, "fixed grid"):
            Wind(*args, geometry=law, tube=8, light_travel=True, material_face=1)
        dark = Wind(*args, geometry=law, mode="cie")
        self.assertIsNone(dark.inputs.chords)

    def test_dark_cone_at_fixed_injection_per_area(self):
        R = 1.e18
        net = hydrogen([13.6, 40.])
        cone = Fluted(R, 1., R, R, omega=np.pi)
        states = []
        for shape, share in ((None, 1.), (cone, .25)):
            w = Wind(np.linspace(0., 3*R, 7), R, net, geometry=shape, mode="cie",
                     mass=1.e20*share, power=5.e35*share,
                     cie_curve=([1.e4, 1.e8], [1.e-22, 1.e-23]))
            end = w.advance(w.initial(.4, 1.e5), 1.e9)
            self.assertIsNone(end.light_boundary)
            states.append(w.profile(end))
        for key in ("density", "pressure", "temperature", "velocity"):
            scale = abs(states[0][key]).max()
            assert_allclose(states[0][key], states[1][key], atol=1.e-11*scale, rtol=0.)
