"""Photon number, axial momentum and arrival times in fixed lobes."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import quad

from rincewind.geometry import Flared
from rincewind.radhydro import Disk, Medium, Wind, hydrogen, rays, tube


def pulse(p, k, source, dt, steps):
    """Top escape per step after a flash confined to the first step."""
    sky = np.zeros(1)
    counts = tube.isotropic(p, sky)
    result = []
    for i in range(steps):
        light, _ = tube.transport(p, k, source*(i == 0), sky, counts, dt)
        counts = light.stored
        result.append(float(light.boundary[1, 0])*dt)
    return np.array(result)


class LobeDelay(unittest.TestCase):
    def test_sky_and_single_step_budgets(self):
        # The lobe narrows twice. One marked disk coincides with a gas face.
        z = np.array([0., .5, 1., 1., 2., 3.])
        r = np.array([1., .3, 1., 1., .2, .8])
        v = np.pi*np.diff(z)*(r[:-1]**2+r[1:]**2+r[:-1]*r[1:])/3.
        sky = np.array([.3, .7])
        eq = 4*np.pi*v[:, None]*sky
        k = 10.**np.random.default_rng(17).uniform(-7., 4., eq.shape)
        for mirror in (False, True):
            p = tube.geometry(z, np.pi*r**2, v, 8, radius=1., faces=np.array([2.]),
                              mirror=mirror)
            counts = tube.isotropic(p, sky)
            assert_allclose(tube.inventory(counts), eq.sum(0)/rays.C)
            for opacity in (k, 0*k):
                light, incident = tube.transport(p, opacity, opacity*eq, sky, counts, .3/rays.C)
                assert_allclose(light.path, eq, rtol=2.e-13)
                assert_allclose(light.radial, 0., atol=1.e-13)
                assert_allclose(light.escaped, incident, rtol=2.e-13)
                assert_allclose(light.stored, counts, rtol=2.e-13)

            for dt in np.array([.1, 1.2, .3])/rays.C:
                light, incident = tube.transport(p, k, eq, sky, counts, dt)
                self.assertTrue(np.all(np.array(light.stored) >= 0.))
                self.assertTrue(np.all(light.boundary[:3] >= 0.))
                self.assertTrue(np.all(abs(light.radial) <= light.path))
                delta = tuple((b-a)/dt for a, b in zip(counts, light.stored))
                assert_allclose(light.escaped+(k*light.path).sum(0)+tube.inventory(delta),
                                incident+eq.sum(0), rtol=2.e-13)
                assert_allclose(light.boundary[3:].sum(0)+tube.momentum(p, delta),
                                0., atol=2.e-12)
                counts = light.stored

            # Empty before and after a flash at fixed opacity. The integral
            # must agree with steady transfer separately at each exit.
            steady, _ = tube.transport(p, k, eq, sky)
            counts = tube.isotropic(p, 0*sky)
            dt = .1/rays.C
            flash, _ = tube.transport(p, k, eq/dt, sky/dt, counts, dt)
            path, boundary = dt*flash.path, dt*flash.boundary
            dt = 2.*p.length.max()/rays.C
            for _ in range(2*len(v)):
                flash, _ = tube.transport(p, k, 0*eq, 0*sky, flash.stored, dt)
                path += dt*flash.path
                boundary += dt*flash.boundary
            assert_array_equal(tube.inventory(flash.stored), 0.)
            assert_allclose(path, steady.path, rtol=2.e-13)
            assert_allclose(boundary, steady.boundary, atol=1.e-13, rtol=2.e-13)

    def test_axial_pulse_and_early_escape(self):
        # Only the two axial directions, eight cells one light-second long.
        cap = np.ones((9, 1, 1))
        p = tube.Paths(np.ones(1), np.array([.5]), cap, cap[:-1], np.zeros((8, 1)),
                       np.tile([rays.C, 0.], (8, 1, 1)), np.full(8, rays.C))
        q = np.zeros((8, 1))
        q[0] = 2.
        for dt in (1., .5, 2.):
            received = pulse(p, 0*q, q/dt, dt, 96)
            time = dt*np.arange(len(received))   # relative to the flash midpoint
            assert_allclose(received.sum(), 1., rtol=1.e-12)
            assert_allclose(received @ time, 7.5, rtol=1.e-12)
            assert_allclose(received @ (time-7.5)**2, .25+7.5*abs(dt-1.), rtol=1.e-12)
            if dt == 1.:
                assert_allclose(received[7:9], [.5, .5])
                assert_array_equal(received[:7], 0.)
            else:
                # With mismatched steps some bins end before the earliest
                # physical arrival (t=7), yet have light in them.
                self.assertGreater(received[time+dt <= 7.].sum(), .001)

        # Optical depth one in the emitting cell. Fluence is exact but
        # escape from this cell is early (physical mean delay 0.418 s).
        received = pulse(p, .5*q/rays.C, q, 1., 9)
        assert_allclose(received.sum(), 1.-np.exp(-1.))
        assert_allclose(received @ np.arange(9)/received.sum(), 7.+1./(np.e-1.)**2)

        # The distant source is the reflection of the near source. Its
        # photons must traverse the extra distance across the plane.
        p = p._replace(twin=(p.cap, p.through))
        q[0], q[1] = 0., 2.
        received = pulse(p, 0*q, q, 1., 12)
        assert_allclose(received[6:], [.5, .5, 0., .5, .5, 0.], atol=1.e-14)

    def test_flash_between_disks(self):
        # An opaque layer flashes across a transparent cylinder. Measure
        # distances in light-seconds. Integrate over disk pairs separated
        # transversely by d, weighting the view factor by the travel time.
        h = 6
        def pairs(d):
            lens = 2*np.arccos(d/2)-.5*d*np.sqrt(4-d*d)
            return (2/np.pi)*d*lens*h*h/np.hypot(h, d)**3
        factor = 2/(2+h*h+np.sqrt((2+h*h)**2-4))
        delay = quad(pairs, 0., 2.)[0]/factor
        z = rays.C*np.arange(h+2)
        area = np.pi*rays.C**2
        k = np.zeros((h+1, 1))
        k[0] = 1.e6/rays.C
        q = 4*k*rays.C  # unit photon rate across the emitting disk
        errors = []
        for n in (6, 32):
            p = tube.geometry(z, np.full_like(z, area), area*np.diff(z), n, radius=rays.C)
            received = pulse(p, k, q, 1., 32)
            assert_array_equal(received[:h], 0.)
            errors.append(abs(received.sum()/factor-1.))
        self.assertLess(errors[1], errors[0])
        self.assertLess(errors[1], 1.e-4)
        assert_allclose(received @ np.arange(len(received))/received.sum(), delay, rtol=1.e-5)

    def test_wind_restart(self):
        R = 1.e18
        net = hydrogen([14., 22., 30.])
        t = R/rays.C
        options = dict(geometry=Flared(R, 5*R), tube=6, tube_faces=[.5*R],
                       background=1.e3, screen=np.tile([0., 1/R], (8, 1)),
                       max_step=t/4, age=[0., t, 2*t], photons=[[0.], [1.e45], [0.]])
        args = np.linspace(0., 3*R, 9), R, net
        w = Wind(*args, **options, light_travel=True)
        start = w.initial(1., 1.e4, ions=[.95, .05])
        middle = w.advance(start, t)
        end = w.advance(start, 2*t)
        self.assertGreater(float(end.shielded[1]), 0.)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"lobe.npz"
            w.save(middle, path)
            with self.assertRaisesRegex(ValueError, "same solver"):
                Wind(*args, **options).resume(path)
            resumed = w.advance(w.resume(path), 2*t)
            for a, b in zip(jax.tree.leaves(end), jax.tree.leaves(resumed)):
                assert_array_equal(a, b)
        r = w.residuals(end)
        assert_allclose(r["photons"]/end.photons[0], 0., atol=1.e-12)
        assert_allclose(r["light_momentum"]/(end.photons[0]*net.photon/rays.C), 0., atol=1.e-12)
        assert_allclose(r["energy"]/start.initial[2], 0., atol=1.e-12)

    def test_scattering_in_mirrored_disk(self):
        from test_radhydro_scattering import mixture
        R = 3.e20
        net, dust = mixture()
        model = Medium(dust=dust, scattering=True, ambient_dust=1.)
        w = Wind(np.linspace(0., 2*R, 9), R, net, geometry=Disk(Flared(R, R), R),
                 tube=4, medium=model, photons=1.e50, light_travel=True, max_step=.25*R/rays.C)
        s = w.advance(w.initial(.2, 1.e6, 1.e7), R/rays.C)
        count, radiant = np.split(tube.inventory(s.stored), 2)
        self.assertTrue(np.any(radiant != count))
        self.assertTrue(np.all(s.light_boundary[5] < 0.))
        r = w.residuals(s)
        assert_allclose(r["photons"]/s.photons[0], 0., atol=1.e-12)
        assert_allclose(r["light_energy"]/(s.photons[0]@net.photon), 0., atol=1.e-12)
        assert_allclose(r["light_momentum"]/(s.photons[0]*net.photon/rays.C), 0., atol=1.e-12)
