"""Checks of radiation in an open lobe, including transmission between disks."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind.geometry import Flared, Tabulated
from rincewind.radhydro import Wind, gas, hydrogen, rays, tube


class OpenLobe(unittest.TestCase):
    def test_radiative_balance_and_reciprocity(self):
        law = Tabulated(1., (1., 2., 3., 4.), (3., 1., 5., 2.))
        g = gas.grid(np.r_[.1, 1., 2., 2.00001, 3., 4.], law.R, geometry=law)
        p = tube.geometry(g.edge, g.area, g.volume, radius=law.R)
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
        h = 10.
        z = np.r_[0., np.linspace(1., 1+h, 101)]
        area = np.full_like(z, np.pi)
        v = np.pi*np.diff(z)
        k = np.zeros((len(v), 1))
        k[0] = 1.e6
        p = tube.geometry(z, area, v, 64, radius=1.)
        light, _ = tube.transport(p, k, 4*np.pi*k*v[:, None], np.zeros(1))
        q = 2+h*h
        exact = 2/(q+np.sqrt(q*q-4))
        assert_allclose(light.boundary[1]/np.pi**2, exact, rtol=.001)

    def test_absorption_escapes_and_restart(self):
        R = 1.e18
        law = Flared(R, 5*R, omega=np.pi)
        net = hydrogen([14., 22., 30.])
        # The source straddles a cell. A screen absorbs in only one band.
        screen = np.tile([0., 1/R], (8, 1))
        for extra in (dict(screen=screen), dict(material_face=4, material_cells=1)):
            w = Wind(np.linspace(0., 3*R, 9), R, net, geometry=law, tube=8,
                     photons=[1.e48, 2.e47], background=1.e4, **extra)
            s = w.initial(10., 1.e4, velocity=1.e6, ions=[.95, .05])
            end = w.advance(s, 1.e7)
            with TemporaryDirectory() as d:
                path = Path(d)/"wind.npz"
                w.save(end, path)
                for a, b in zip(jax.tree.leaves(w.resume(path)), jax.tree.leaves(end)):
                    assert_array_equal(a, b)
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
                        dict(tube=8, light_travel=True)):
            with self.assertRaises(ValueError):
                Wind(*args, geometry=law, **options)
        dark = Wind(*args, geometry=law, mode="cie")
        self.assertIsNone(dark.inputs.chords)
