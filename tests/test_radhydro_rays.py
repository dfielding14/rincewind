"""Transport of an isotropic background and radiation from the gas itself."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.radhydro import rays


class Annuli(unittest.TestCase):
    def test_shell_geometry_and_dark_center(self):
        edges = np.array([.3, 1., 1.001, 1.3, 4.])
        chords = rays.chords(edges, [0., .1, 1.2, 4.])
        volume = 4*np.pi/3*np.diff(edges**3)
        assert_allclose(2*chords.length @ chords.area, volume)
        assert_allclose(chords.bridge @ chords.area, 4*np.pi/3*edges[0]**3)
        # Integral of |mu| over one hemisphere equals 1/4 of the full sphere.
        assert_allclose(chords.radial @ chords.area, .25*volume)
        assert_allclose(chords.fraction.sum(axis=1), .5)
        self.assertTrue(np.all(chords.length >= chords.radial))
        with self.assertRaisesRegex(ValueError, "whole"):
            rays.chords(edges, edges)

    def test_isotropic_background(self):
        edges = np.array([.2, 1., 3., 5.])
        chords = rays.chords(edges, [0., .1, .7, 2., 5.])
        volume = 4*np.pi/3*np.diff(edges**3)
        k = np.zeros((3, 1))
        sky = np.array([1.])
        for start in [None, rays.isotropic(chords, sky)]:
            field = rays.transport(chords, k, k, sky, start, 1./rays.C)
            assert_allclose(field.path[:, 0], 4*np.pi*volume)
            assert_allclose(field.radial[:, 0]/volume, 0., atol=1.e-14)
            if start is not None:
                assert_allclose(rays.inventory(field.stored), rays.inventory(start))

    def test_all_photon_groups_close(self):
        rng = np.random.default_rng(65)
        edges = np.r_[.2, np.geomspace(.3, 5., 8)]*rays.C
        chords = rays.chords(edges, np.r_[0., edges])
        tau = 10.**rng.uniform(-9., 7., (8, 4))
        k = tau/np.diff(edges)[:, None]
        sources = 1.e24*rng.random(k.shape)
        sky = rng.random(4)
        incoming = sources.sum(axis=0) + 4*np.pi**2*edges[-1]**2*sky
        for initial in [None, rays.isotropic(chords, sky)]:
            dt = 1.4
            field = rays.transport(chords, k, sources, sky, initial, dt)
            storage = 0.
            if initial is not None:
                storage = (rays.inventory(field.stored)-rays.inventory(initial))/dt
            outgoing = (field.path*k).sum(axis=0) + field.escaped + storage
            assert_allclose(outgoing, incoming, rtol=1.e-13)
            self.assertTrue(np.all(abs(field.radial) <= field.path))

    def test_angular_convergence(self):
        # The mean distance to the edge of a transparent, uniformly
        # emitting ball along any given direction is 3R/4.
        errors = []
        for n in (4, 64):
            chords = rays.chords([0., 1.], np.linspace(0., 1., n+1))
            field = rays.transport(chords, np.zeros((1, 1)), np.ones((1, 1)), np.zeros(1))
            errors.append(abs(float(field.path[0, 0])-.75))
        self.assertLess(errors[1], 1.e-3)
        self.assertLess(errors[1], .02*errors[0])

    def test_opaque_screen_at_any_step_length(self):
        # A flash crosses a one-light-second absorber. Change dt after
        # shutoff. No redistribution of stored light may bypass the screen.
        tau = np.array([0., 1.e-8, .1, 1., 20., 80.])
        for incident, born in [(1., 0.), (0., 1.)]:
            p, e, _ = rays.weights(tau)
            steady = p*incident + e*born
            first, _, held = rays.segment(rays.C, tau/rays.C, incident, born,
                                          np.zeros_like(tau), .125)
            if not born:
                assert_allclose(first, 0.)
            last, _, held = rays.segment(rays.C, tau/rays.C, 0., 0., held, 4.)
            assert_allclose(held, 0.)
            assert_allclose(.125*first+4.*last, .125*steady, rtol=1.e-12, atol=0.)

    def test_annuli_resolve_the_source_edge(self):
        for inner, outer in [(0., 1.), (.1, 50.), (0., 50.)]:
            sky = rays.source_annuli(inner, 1., outer, 16)
            self.assertEqual(len(sky), 17)
            self.assertTrue(np.all(np.diff(sky) > 0.))
            for edge in [0., inner, 1., outer]:
                self.assertIn(edge, sky)
        with self.assertRaises(ValueError):
            rays.source_annuli(0., 1., 20., 2)
