"""Delay resolution on fixed mean chords without changing the gas grid."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind.geometry import Flared
from rincewind.radhydro import Disk, Medium, Wind, echo, hydrogen, rays, tube
from test_lobe_delay import pulse


def axial(times):
    """One ray in each direction, unit cross section, distances in light-seconds."""
    width = rays.C*np.asarray(times)
    cap = np.ones((len(width)+1, 1, 1))
    return tube.Paths(np.ones(1), np.array([.5]), cap, cap[:-1], np.zeros((len(width), 1)),
                      width[:, None, None]*[1., 0.], width)


class DelayGrid(unittest.TestCase):
    def test_remainder_and_cap(self):
        p = tube.subdivide(axial([0., 4.25, 10.]), 1., 5)
        assert_allclose(p.pieces[:, :, 0, 0]/rays.C, [[0.]*5, [1., 1., 1., 1., .25], [2.]*5])
        assert_allclose(p.pieces.sum(1), p.length)
        # An incident impulse. The variances of the pieces add, even
        # when absorption suppresses the transmitted amplitude.
        k = np.ones((3, 1))*.1/rays.C
        counts = tube.isotropic(p, np.zeros(1))
        time = np.arange(96)
        received = []
        for i in time:
            sky = np.array([float(i == 0)/(2*np.pi)])
            light, _ = tube.transport(p, k, 0*k, sky, counts, 1.)
            counts = light.stored
            received.append(float(light.boundary[1, 0]))
        received = np.array(received)*np.exp(1.425)
        assert_allclose(received.sum(), 1., rtol=1.e-12)
        assert_allclose(received @ time, 14.25, rtol=1.e-12)
        assert_allclose(received @ (time-14.25)**2, .25*.75+5.*2., rtol=1.e-12)
        self.assertGreater(received[time+1 < 14.25].sum(), 0.)

    def test_uniform_flash(self):
        p = axial([4., 6.])
        split = tube.subdivide(p, 1., 6)
        q = np.array([[2.], [0.]])
        # A one-second pulse in the first cell. The physical delay
        # ranges from six to ten seconds with a uniform distribution.
        self.assertGreater(pulse(p, 0*q, q, 1., 6).sum(), .01)
        bins = pulse(split, 0*q, q, 1., 12)
        assert_allclose(bins, [0.]*6+[.125, .25, .25, .25, .125, 0.], atol=1.e-14)

        # Unit optical depth within the source. Subdivision also improves
        # the mean escape time from the emitting cell.
        k = np.array([[.25/rays.C], [0.]])
        exact = 6.+4.*(1.-1./(np.e-1.))
        received = pulse(split, k, q, 1., 12)
        assert_allclose(received.sum(), 1.-np.exp(-1.), rtol=1.e-13)
        self.assertLess(abs(received @ np.arange(12)/received.sum()-exact), .025)
        full = echo.harmonic(p, k, q, 0., .5)
        pieces = echo.harmonic(split, k, q, 0., .5)
        for a, b in zip(jax.tree.leaves(full), jax.tree.leaves(pieces)):
            assert_array_equal(a, b)

    def test_validation(self):
        for seconds, cap in ((0., 2), (-1., 3), (np.inf, 2), (np.nan, 2), (True, 2),
                             (1., 0), (1., -1), (1., 1.5), (1., True)):
            with self.assertRaises(ValueError):
                tube.subdivide(axial([1.]), seconds, cap)
        for options in (dict(light_travel=True, material_face=1), dict(geometry=Flared(1., 2.), tube=6)):
            with self.assertRaisesRegex(ValueError, "light_grid"):
                Wind([0., 1., 2.], 1., hydrogen(), light_grid=(1., 4), **options)

    def test_sky_and_variable_steps(self):
        z = np.array([0., .25, 1., 2.])
        r = np.array([1., .5, .5, 2.])
        v = np.pi*np.diff(z)*(r[:-1]**2+r[1:]**2+r[:-1]*r[1:])/3.
        p = tube.geometry(z, np.pi*r**2, v, 8, radius=1., faces=np.array([.25]))
        p = tube.subdivide(p, .2/rays.C, 6)
        sky = np.array([.3, 1.])
        eq = 4*np.pi*v[:, None]*sky
        k = np.array([[0., 1.], [.2, .4], [2., 1.e4]])
        counts = tube.isotropic(p, sky)
        light, _ = tube.transport(p, k, k*eq, sky, counts, .25/rays.C)
        assert_allclose(light.path, eq, rtol=1.e-13)
        assert_allclose(light.stored, counts, rtol=1.e-13)
        for dt in np.array([.01, .2, .6])/rays.C:
            light, incident = tube.transport(p, k, eq, sky, counts, dt)
            delta = tuple((b-a)/dt for a, b in zip(counts, light.stored))
            assert_allclose(light.escaped+(k*light.path).sum(0)+tube.inventory(delta),
                            incident+eq.sum(0), rtol=1.e-13)
            assert_allclose(light.boundary[3:].sum(0)+tube.momentum(p, delta), 0., atol=1.e-12)
            self.assertTrue(np.all(np.array(light.stored) >= 0.))
            self.assertTrue(np.all(abs(light.radial) <= light.path))
            counts = light.stored

    def test_scattering_and_restart(self):
        from test_radhydro_scattering import mixture
        R = 3.e20
        net, dust = mixture()
        model = Medium(dust=dust, scattering=True, ambient_dust=1.)
        t = R/rays.C
        def wind(target):
            return Wind(np.linspace(0., 2*R, 9), R, net, geometry=Disk(Flared(R, R), R),
                        tube=4, medium=model, photons=1.e50, background=10., light_travel=True,
                        light_grid=(target, 4), max_step=t/8)
        w = wind(t/8)
        s = w.advance(w.initial(.2, 1.e6, 1.e7), .31*t)
        end = w.advance(s, t)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"lobe.npz"
            w.save(s, path)
            with self.assertRaisesRegex(ValueError, "same solver"):
                wind(t/12).resume(path)
            resumed = w.advance(w.resume(path), t)
            for a, b in zip(jax.tree.leaves(end), jax.tree.leaves(resumed)):
                assert_array_equal(a, b)
        self.assertTrue(np.all(end.light_boundary[5] < 0.))
        r = w.residuals(end)
        assert_allclose(r["photons"]/end.photons[0], 0., atol=1.e-12)
        assert_allclose(r["light_energy"]/(end.photons[0]@net.photon), 0., atol=1.e-12)
        assert_allclose(r["light_momentum"]/(end.photons[0]*net.photon/rays.C), 0., atol=1.e-12)
