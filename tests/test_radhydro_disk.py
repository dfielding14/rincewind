"""Finite axial sources, symmetric pressure and radiation crossing the plane."""

from functools import partial
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import quad

from rincewind import radhydro as rh
from rincewind.geometry import Flared, Fluted
from rincewind.radhydro import gas, material, rays, riemann, tube
from test_radhydro_area import integrals


class DiskLaunch(unittest.TestCase):
    def test_volume_and_source_on_a_moving_grid(self):
        # With this exterior, A = pi (1 + z²) everywhere.
        model = rh.Disk(Flared(1., 1., 2*np.pi), 1.)
        edges = np.array([0., .2, .7, 1.3, 1.8, 2.5])
        base = gas.grid(edges, 1., geometry=model)
        mesh = material.setup(base, 3, 1., [], None, None)
        for g in (base, material.grid(mesh, 1.6, geometry=model)):
            z = np.asarray(g.edge)
            x = np.minimum(z, 1.)
            assert_allclose(g.area, np.pi*(1+z*z))
            assert_allclose(g.volume, np.pi*np.diff(z+z**3/3))
            assert_allclose(g.volume*g.center, np.pi*np.diff(z*z/2+z**4/4))
            assert_allclose(g.source, np.diff(3*x+x**3)/4)
            assert_allclose(model.dlog_area(z), 2*z*z/(1+z*z))
            assert_allclose(model.d2log_area(z), 4*z*z/(1+z*z)**2)
            sub = rays.split(g, 1., geometry=model)
            assert_allclose(np.bincount(sub.parent, sub.stars), g.source)
        with self.assertRaisesRegex(ValueError, "midplane"):
            gas.grid(edges[1:], 1., geometry=model)
        with self.assertRaisesRegex(ValueError, "radius"):
            rh.Disk(model.outer, 0.)
        with np.errstate(divide="ignore"), self.assertRaisesRegex(ValueError, "finite potential"):
            gas.grid(edges, 1., np.log, geometry=model)
        from rincewind.wind import simulate
        with self.assertRaisesRegex(ValueError, "geometry"):
            simulate(rsrc=1., geometry=model)

    def test_pressure_at_the_stationary_plane(self):
        law = rh.Disk(Fluted(1., 1., 1., 1., omega=np.pi), 1.)
        g = gas.grid(np.linspace(0., 2., 9), 1., geometry=law)
        for speed in (-5., 0., .7, 5.):
            flux, force = jax.jit(gas.fluxes)(g, integrals(g, speed=speed))
            p, _ = riemann.star(np.array([1., -speed, 1.]), np.array([1., speed, 1.]))
            assert_array_equal(np.asarray(flux)[0, [0, 2, 3]], 0.)
            assert_allclose(flux[0, 1], np.pi*p, rtol=1.e-13)
            if speed == 0.:
                assert_allclose(force, np.diff(flux[:, 1]), atol=2.e-14)
        mesh = material.setup(g, 5, 1., [], None, None)
        h, flux, _, ok = jax.jit(partial(material.stage, geometry=law))(
            mesh, g, integrals(g, speed=.2), .05)
        self.assertTrue(ok)
        self.assertGreater(h.edge[5], g.edge[5])
        assert_array_equal(np.asarray(flux)[0, [0, 2, 3]], 0.)
        # A ray through the disk in the sky plane misses the old pointed lobe.
        view = rh.CircularLobe(90.)
        ds, _ = view.paths(g, [[.8, .1]])
        assert_allclose(ds.sum(), 1.2)
        old = gas.grid(g.edge, 1., geometry=law.outer)
        assert_array_equal(view.paths(old, [[.8, .1]])[0], 0.)

    def test_twin_source_and_axial_impulse(self):
        # Uniform transparent cylinder of radius 1 emits one photon/s
        # in each half of |z| < 1. Integrate the light reaching z = 2.
        def overlap(d):
            return 2*np.arccos(d/2)-.5*d*np.sqrt(4-d*d)

        def pairs(d):
            return d*overlap(d)*(1/np.hypot(1., d)-1/np.hypot(3., d))

        def impulse(d):
            return overlap(d)*(np.arctan2(1., d)-d/(1.+d*d))

        exact = quad(pairs, 0., 2.)[0]/(2*np.pi)
        crossing = -quad(impulse, 0., 2.)[0]/(2*np.pi)
        z = np.linspace(0., 2., 65)
        v = np.pi*np.diff(z)
        p = tube.geometry(z, np.full_like(z, np.pi), v, 32, radius=1.,
                          faces=np.arange(1, 4)/4, mirror=True)
        stars = (z[1:, None] <= 1.)/32
        light, _ = tube.transport(p, 0*stars, stars, np.zeros(1))
        assert_allclose(light.boundary[1], exact, rtol=.008)
        assert_allclose(light.escaped, 1., rtol=1.e-13)
        assert_allclose(light.boundary[5], crossing, rtol=.005)
        # In equilibrium the exterior impulse balances the light passing
        # in both directions through z=0. Matter receives none.
        k = z[1:, None]
        light, sky = tube.transport(p, k, k*4*np.pi*v[:, None], np.ones(1))
        assert_array_equal(light.boundary[0], 0.)
        assert_allclose(light.escaped, sky, rtol=1.e-13)
        assert_allclose(light.path[:, 0], 4*np.pi*v, rtol=1.e-12)
        assert_allclose(light.radial, 0., atol=1.e-13)
        assert_allclose(light.boundary[3:, 0], [4*np.pi**2/3, 0., -4*np.pi**2/3],
                        atol=1.e-13)

    def test_dusty_clouds_at_the_plane(self):
        from rincewind.clouds import Clouds
        from test_radhydro_scattering import mixture

        R = 3.e20
        net, dust = mixture()
        model = rh.Medium(dust=dust, scattering=True, ambient_dust=1.,
                          clouds=Clouds(1.e18, 2.e6, 1.e33, 7.e11))
        law = rh.Disk(Flared(R, R, 2*np.pi), R)
        w = rh.Wind(np.linspace(0., 2*R, 11), R, net, geometry=law, tube=4,
                    medium=model, photons=1.e50, background=10., mass=1.e22, power=1.e37)
        # Clouds approach the midplane. No material can enter or leave there.
        s = w.initial(.2, 1.e6, 1.e7, clouds=rh.CloudSeed(1.e-26, -1.e7))
        end = w.advance(s, 1.e10)
        assert_array_equal(np.asarray(end.boundary)[0, [0, 2, 3, 4]], 0.)
        self.assertLess(end.boundary[0, 1], 0.)
        assert_array_equal(w.transfers(end)["dust_inner_outflow"], 0.)
        self.assertGreater(end.photons[2, 1], 0.)
        err = w.residuals(end)
        for key, scale in zip(("mass", "momentum", "energy"), s.initial[:3]):
            assert_allclose(err[key]/scale, 0., atol=1.e-12)
        assert_allclose(err["photons"]/end.photons[0], 0., atol=1.e-12)
        assert_allclose(err["light_momentum"]/(end.photons[0]*net.photon/rays.C),
                        0., atol=1.e-12)
        assert_allclose(err["light_energy"]/(end.photons[0]@net.photon), 0., atol=1.e-12)

    def test_two_cylinders_seen_along_the_axis(self):
        R = 1.e18
        law = rh.Disk(Flared(R, R, np.pi), R)
        w = rh.Wind([0., .5*R, R], R, rh.hydrogen([14., 20.]), geometry=law,
                    tube=4, screen=np.full((2, 1), 1/R), background=2.,
                    photons=4*np.pi**2*R**2)
        s = w.initial(1., 1.e4, ions=[0., 1.])
        xy = [[0., 0.]]
        near, far = [rh.intensity(w, s, xy, view=rh.CircularLobe(0., side),
                                  transmission=True) for side in (1, -1)]
        # Each cylinder has optical depth and stellar source function one.
        assert_allclose(near["stars"], far["stars"])
        assert_allclose(near["transmission"], np.exp(-1.))
        assert_allclose(near["stars"]+near["transmission"]*far["stars"], 1.-np.exp(-2.))
        assert_allclose(near["transmission"]*far["background"], 2.*np.exp(-2.))
