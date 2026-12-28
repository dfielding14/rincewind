"""Phase and photon balance of periodic light along fixed mean chords."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.radhydro import echo, rays, tube


class PeriodicLight(unittest.TestCase):
    def test_uniform_source_and_screen(self):
        # Axial rays. A transparent source spans one light-second.
        # Its light crosses a screen two light-seconds long, optical depth one.
        cap = np.ones((3, 1, 1))
        width = rays.C*np.array([1., 2.])
        p = tube.Paths(np.ones(1), np.array([.5]), cap, cap[:-1], np.zeros((2, 1)),
                       width[:, None, None]*[1., 0.], width)
        k = np.array([[0.], [.5/rays.C]])
        q = np.array([[2j], [0.]])
        omega = np.array([0., 1.e-8, -.1, .5, 2*np.pi, 12.])
        light, _, _ = echo.harmonic(p, k, q, 0., omega)
        # Average exp(-i omega t) over delays between 2 and 3 seconds.
        expected = 1j*np.exp(-1.-2.5j*omega)*np.sinc(omega/(2*np.pi))
        assert_allclose(light.boundary[1], expected, atol=1.e-14, rtol=1.e-13)

        # With unit optical depth in the source, light that gets through
        # spends 1 - 1/(e - 1) seconds there on average.
        k[0] = 1./rays.C
        light, _, _ = echo.harmonic(p, k, q, 0., omega)
        response = light.boundary[1, 1]/light.boundary[1, 0]
        assert_allclose(-np.angle(response)/omega[1], 3.-1./(np.e-1.), rtol=1.e-12)

    def test_split_cluster_source(self):
        from examples.ionizing_cluster import cluster, pc
        from rincewind.geometry import Flared

        w = cluster(geometry=Flared(50*pc, 250*pc, omega=np.pi), tube=16)
        state = w.initial(.001, 8000., ions=[1., 0.])
        p, net = w.inputs.chords, w.inputs.plasma
        k = (state.ions*net.weight) @ net.sigma / w.inputs.grid.volume[:, None]
        stars = .01*w.inputs.history[1][0, 2:]
        q = p.source.stars[:, None]*stars
        omega = 2*np.pi/(3000*31557600.)
        with self.assertRaisesRegex(ValueError, "split radiation grid"):
            echo.harmonic(p, k, q, 0., omega)
        k = k[p.source.parent]
        dc, _, _ = echo.harmonic(p, k, q, 0., 0.)
        light, _, _ = echo.harmonic(p, k, q, 0., omega)
        response = light.boundary[1].sum()/dc.boundary[1].sum()
        self.assertTrue(0. < abs(response) < 1.)
        self.assertTrue(200*pc/rays.C < -np.angle(response)/omega < 300*pc/rays.C)

    def test_vacuum_cavity(self):
        p = rays.chords(rays.C*np.array([.7, 1., 2.]), rays.C*np.array([0., .7, 1.5, 2.]))
        omega = .8
        sky = (.2-.5j)/rays.C**2
        dark = np.zeros((2, 1))
        light, incident, count = echo.harmonic(p, dark, dark, sky, omega)
        beam = 4*np.pi*p.area*sky
        t = (2*p.length.sum(0)+p.bridge)/rays.C
        assert_allclose(light.escaped, beam @ np.exp(-1j*omega*t), rtol=1.e-13)
        assert_allclose(light.escaped+1j*omega*count, incident, rtol=1.e-13)
        self.assertGreater(abs(count[0]-light.path.sum()/rays.C), .1)

    def test_balance_and_stationary_limit(self):
        z = np.arange(4.)*rays.C
        area = np.full_like(z, np.pi*rays.C**2)
        k = np.array([[0., 1.], [.1, 100.], [3., .01]])/rays.C
        q = np.array([[2., 4.], [3., 1.], [0., 1.]])
        sky = np.array([.1, .5])/rays.C**2
        lobes = [tube.geometry(z, area, area[1:]*np.diff(z), 6, radius=z[1], mirror=m)
                 for m in (False, True)]
        for p in (*lobes, rays.chords(z, z)):
            dc, _, _ = echo.harmonic(p, k, q, sky, 0.)
            steady = (tube.transport(p, k, q, sky)[0] if isinstance(p, tube.Paths)
                      else rays.transport(p, k, q, sky))
            assert_allclose(dc.path, steady.path, rtol=2.e-13)
            assert_allclose(dc.escaped, steady.escaped, rtol=2.e-13)
            omega = 1.6
            source = q*np.exp(1j*z[:-1, None]/rays.C)
            light, incident, count = echo.harmonic(p, k, source, -1j*sky, omega)
            absorbed = (k*light.path).sum(0)
            assert_allclose(light.escaped+absorbed+1j*omega*count, incident+source.sum(0),
                            rtol=2.e-13)
            if light.boundary is not None:
                impulse = light.boundary[3:].sum(0)
                assert_allclose(impulse+1j*omega*light.radial.sum(0)/rays.C, 0., atol=2.e-13)
