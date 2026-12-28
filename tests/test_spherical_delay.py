"""Travel, absorption and recoil on subdivided spherical rays."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind.radhydro import Medium, Wind, echo, hydrogen, rays


class SphericalDelay(unittest.TestCase):
    def test_beam_through_cavity(self):
        # One ray spends 5 seconds in gas on each side of a 4 s cavity.
        length = rays.C*np.array([[2.], [3.]])
        mu = np.array([[.25], [.75]])
        p = rays.Chords(np.ones(1), length, mu*length, np.array([4*rays.C]),
                        np.full((2, 1), .5))
        p = rays.subdivide(p, 1., 4)
        k = np.array([[.1], [.2]])/rays.C
        sky = np.array([1./(4*np.pi)])
        held = rays.isotropic(p, 0*sky)
        for i in range(16):
            light = rays.transport(p, k, 0*k, sky*(i == 0), held, 1.)
            held = light.stored
            assert_allclose(light.escaped, np.exp(-1.6)*(i == 14), atol=1.e-14)
            assert_allclose(held[2].sum(), np.exp(-.8)*(5 <= i < 9), atol=1.e-14)
            assert_allclose(light.radial, mu*light.path*(-1 if i < 9 else 1))
        harmonic, _, _ = echo.harmonic(p, k, 0*k, sky, .25)
        assert_allclose(harmonic.escaped, np.exp(-1.6-3.5j), rtol=1.e-13)

    def test_background_and_integrated_pulse(self):
        z = np.array([.3, .5, 1., 2.])
        p = rays.subdivide(rays.chords(z, [0., .25, 1., 2.]), .2/rays.C, 4)
        v = (4*np.pi/3)*np.diff(z**3)
        sky = np.array([.3, .7])
        k = np.array([[0., .1], [1., 100.], [2., 0.]])
        eq = 4*np.pi*v[:, None]*sky
        held = rays.isotropic(p, sky)
        field = rays.transport(p, k, k*eq, sky, held, .2/rays.C)
        assert_allclose(field.path, eq, rtol=1.e-13)
        assert_allclose(field.radial, 0., atol=1.e-13)
        assert_allclose(rays.inventory(field.stored), rays.inventory(held), rtol=1.e-13)

        # A flash at fixed opacity. Change steps and drain the remaining
        # inventory. Integrate both moments over the whole event.
        steady = rays.transport(p, k, eq, sky)
        held = rays.isotropic(p, 0*sky)
        path = radial = escape = 0.
        for i, dt in enumerate(np.r_[.25, .02, .4, np.ones(30)]/rays.C):
            rate = float(i == 0)/dt
            field = rays.transport(p, k, rate*eq, rate*sky, held, dt)
            held = field.stored
            self.assertTrue(all(np.all(x >= 0.) for x in held))
            path += dt*field.path
            radial += dt*field.radial
            escape += dt*field.escaped
            assert_allclose(escape+(k*path).sum(0)+rays.inventory(held),
                            eq.sum(0)+4*np.pi*p.area.sum()*sky, rtol=2.e-13)
        assert_array_equal(rays.inventory(held), 0.)
        assert_allclose(path, steady.path, rtol=2.e-13)
        assert_allclose(radial, steady.radial, rtol=2.e-13, atol=1.e-13)
        assert_allclose(escape, steady.escaped, rtol=2.e-13)

    def test_pulse_restart(self):
        R = 1.e18
        t = R/rays.C
        net = hydrogen([14., 30.])
        edges = np.linspace(.25*R, 2.*R, 8)
        annuli = np.r_[edges[0]*np.sin(np.linspace(0., np.pi/2, 5)), edges[1:]]
        def wind(target):
            return Wind(edges, R, net, annuli=annuli, age=[0., .3*t, t],
                        photons=[[0.], [1.e45], [0.]], self_light=False,
                        light_travel=True, light_grid=(target, 8), max_step=t/8)
        w = wind(t/8)
        s = w.initial(1., 1.e4, ions=[1., 0.])
        start = w.advance(s, .3*t)
        self.assertGreater(float(start.stored[2].sum()), 0.)
        end = w.advance(s, t)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"pulse.npz"
            w.save(start, path)
            with self.assertRaisesRegex(ValueError, "same solver"):
                wind(t/10).resume(path)
            resumed = w.advance(w.resume(path), t)
            for a, b in zip(jax.tree.leaves(end), jax.tree.leaves(resumed)):
                assert_array_equal(a, b)
        r = w.residuals(end)
        assert_allclose(r["photons"]/end.photons[0], 0., atol=1.e-12)
        assert_allclose(r["energy"]/s.initial[2], 0., atol=1.e-12)

    def test_dust_scattering(self):
        from test_radhydro_scattering import mixture
        net, dust = mixture()
        R = 3.e20
        step = R/(8*rays.C)
        w = Wind(np.linspace(0., 2*R, 9), R, net, photons=1.e50, background=10.,
                 medium=Medium(dust=dust, scattering=True, ambient_dust=1.),
                 light_travel=True, light_grid=(step, 5), max_step=step)
        s = w.advance(w.initial(.2, 1.e6, 1.e7), 4.*step)
        count, radiant = np.split(rays.inventory(s.stored), 2)
        self.assertTrue(np.any(radiant != count))
        assert_array_equal(s.stored[2], 0.)
        r = w.residuals(s)
        assert_allclose(r["photons"]/s.photons[0], 0., atol=1.e-12)
        assert_allclose(r["light_energy"]/(s.photons[0]@net.photon), 0., atol=1.e-12)
