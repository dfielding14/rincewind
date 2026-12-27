"""Three-dimensional pencil beams through an explicitly circular outflow."""

from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind.geometry import Fluted
from rincewind.physics import GAMMA
from rincewind.radhydro import Wind, columns, hydrogen, intensity, project_halo
from rincewind.radhydro.observing import CircularLobe, lengths


def cone(z, k):
    z = np.asarray(z)
    return SimpleNamespace(edge=z, area=np.pi*(k*z)**2, volume=np.pi*k*k*np.diff(z**3)/3)


class Apertures(unittest.TestCase):
    def test_spherical_supply_through_a_disk(self):
        # This radial flow has unit speed and constant mass rate 4 pi.
        def sphere(r):
            if np.any(r > 30.):
                raise ValueError("Radius outside the halo")
            return np.stack((r**-2, -np.ones_like(r), r**-3), axis=-1)

        shape = Fluted(1., .2, 3., .5, omega=2*np.pi)
        z = np.geomspace(.5, 20., 32)
        b = shape.area(z)/(np.pi*z*z)
        fraction = .5*(1-1/np.sqrt(1+b))
        for n in (2, 32):
            disk = project_halo(sphere, shape, samples=n)
            rho, v, p = disk(z).T
            assert_allclose(-shape.area(z)*rho*v, 4*np.pi*fraction, rtol=1.e-14)
        assert_allclose(rho, np.log1p(b)/(b*z*z), rtol=1.e-14)
        assert_allclose(p, 4*fraction/(b*z**3), rtol=1.e-14)
        assert_allclose(disk(z[0]), [rho[0], v[0], p[0]])
        hot = project_halo(sphere, shape, thermalize=True)(z)
        assert_allclose(hot[:, 2]-p, .5*(GAMMA-1)*rho*(1.-v*v), rtol=1.e-14)
        with self.assertRaisesRegex(ValueError, "outside"):
            disk(29.)

    def test_disk_reservoir_with_light(self):
        R = 1.e19
        def sphere(r):
            d = 1.e-24*(R/r)**2
            return np.stack((d, np.full_like(d, -1.e6), 6.e13*d), axis=-1)
        shape = Fluted(R, .6, 2*R, .25*R)
        disk = project_halo(sphere, shape)
        z = R*np.linspace(.5, 4., 8)
        wind = Wind(z, R, hydrogen([14., 22.]), reservoir=disk, geometry=shape,
                    tube=4, photons=1.e49, material_face=3)
        end = wind.advance(wind.initial_flow(disk), 1.e9)
        rho, v, _ = disk(z[-1])
        assert_allclose(end.boundary[1, 0], end.time*rho*v*shape.area(z[-1]), rtol=1.e-13)
        assert_allclose(end.boundary.sum(axis=0), end.out, rtol=1.e-13)
        assert_allclose(end.light_boundary[:3].sum(axis=0), end.photons[3], rtol=1.e-13)
        res = wind.residuals(end)
        assert_allclose(res["energy"]/end.initial[2], 0., atol=1.e-12)

    def test_oblique_cone(self):
        # Solve the wall equation x² + (y - z sin i)²/cos² i = k²z².
        k = .5
        g = cone([0., 1., 4.], k)
        s, c = np.sqrt(3)/2, .5
        A = s*s - (k*c)**2
        x, y = .3, 1.
        h = np.sqrt((k*y)**2 - A*x*x)
        lo, hi = (s*y-c*h)/A, (s*y+c*h)/A
        self.assertLess(lo, 1.)
        self.assertGreater(hi, 1.)
        for side in (1, -1):
            ds, mu = CircularLobe(60., side).paths(g, [(x, side*y), (x, -side*y)])
            assert_allclose(ds, [[(1.-lo)/c, (hi-1.)/c], [0., 0.]], rtol=1.e-13)
            assert_allclose(mu, -side*c)

    def test_parallel_to_cone_wall(self):
        # At i=45 degrees the first intersection is at z=y/sqrt(2).
        g = cone([0., 1., 2.], 1.)
        for i in (45., 45.-1.e-9, 45.+1.e-9):
            ds, _ = CircularLobe(i).paths(g, (0., 1.))
            assert_allclose(ds, [[np.sqrt(2)-1., np.sqrt(2)]], rtol=1.e-10)

    def test_side_on_cylinder(self):
        g = SimpleNamespace(edge=np.array([0., 2., 4.]), area=np.full(3, np.pi),
                            volume=np.full(2, 2*np.pi))
        ds, mu = CircularLobe(90).paths(g, [(.6, 1.), (.6, 2.), (-1.1, 3.)])
        assert_allclose(ds, [[1.6, 0.], [0., 1.6], [0., 0.]])
        assert_array_equal(mu, 0.)
        ds, _ = CircularLobe(90.-1.e-10).paths(g, [(.6, 1.)])
        assert_allclose(ds, [[1.6, 0.]])

    def test_annuli_recover_volumes(self):
        # Scale one frustum's volume to mimic an unresolved curved wall.
        g = SimpleNamespace(edge=[0., 1., 2.], area=np.pi*np.array([0., 1., .25]),
                            volume=np.pi*np.array([1/3, (7/12)*1.6**2]))
        # Along the axis ds is linear in sky radius b on each interval.
        # Two-point Gauss quadrature integrates 2π b ds db exactly.
        edge = np.array([0., .8, 1., 1.6])
        db = np.diff(edge)[:, None]/2
        b = edge[:-1, None] + db*(1.+np.array([-1., 1.])/np.sqrt(3.))
        xy = np.column_stack((.6*b.ravel(), .8*b.ravel()))
        ds, _ = CircularLobe(0.).paths(g, xy)
        assert_allclose((2*np.pi*b*db).ravel() @ ds, g.volume, rtol=1.e-14)

    def test_stars_and_wind_behind_absorbing_cell(self):
        L, R, Q = 1.e18, .75e18, 1.e44
        net = hydrogen([14., 22.])
        geometry = Fluted(R, 1., R, R, omega=np.pi)
        w = Wind([0., L, 2*L], R, net, geometry=geometry, tube=4,
                 photons=Q, background=.1)
        state = w.initial(1., 1.e4, ions=[[0., 1.], [1., 0.]])
        b = np.array([.25, .875])*L
        xy = np.column_stack((b, 0*b))
        near, far = CircularLobe(0), CircularLobe(180)
        assert_allclose(columns(w, state, xy, view=near), np.column_stack((L+0*b, L-b)))
        forward = intensity(w, state, xy, view=near)
        reverse = intensity(w, state, xy, view=far)
        transmit = np.exp(-L*net.sigma[0, 0])
        assert_allclose(forward["background"], .1*transmit)
        assert_allclose(reverse["background"], forward["background"])
        # R cuts the ionized cell. Only its inner part contains stars.
        source = Q/(4*np.pi * (np.pi*R**3/3))
        assert_allclose(reverse["stars"][:, 0], source*np.maximum(R-b, 0.))
        self.assertTrue(np.all(reverse["wind"] > 0.))
        for key in ("wind", "stars"):
            assert_allclose(forward[key], reverse[key]*transmit)
        for function in (columns, intensity):
            with self.assertRaisesRegex(ValueError, "CircularLobe"):
                function(w, state, [0.])
        with self.assertRaisesRegex(ValueError, "CircularLobe"):
            lengths(w.grid(state), [0.])

    def test_invalid_views(self):
        for angle, side in [(200., 1), (np.nan, 1), (80., 0)]:
            with self.assertRaises(ValueError):
                CircularLobe(angle, side)
        for xy in [0., (0., np.inf), [(1., 2., 3.)]]:
            with self.assertRaisesRegex(ValueError, "sky"):
                CircularLobe(80.).paths(cone([0., 1.], 1.), xy)
