"""Reference solutions for central and diffuse spherical radiation."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.radiation.transfer import transport


class SphericalTransfer(unittest.TestCase):
    def test_central_point(self):
        x = np.array([0., 1., 3., 4.])
        a, b = x[:-1], x[1:]
        k = np.array([[0., .4], [0., 2.], [0., .1]])
        field = transport(x, k, [2., 3.], np.zeros_like(k))
        volume = 4*np.pi/3*(b**3-a**3)
        # Volume average of 2/(4 pi r²) remains finite in the central cell.
        assert_allclose(field.path[0, :, 0]/volume, 6/(4*np.pi*(a*a+a*b+b*b)))
        faces = 3*np.exp(-np.r_[0., np.cumsum((b-a)*k[:, 1])])
        assert_allclose(field.path[0, :, 1]*k[:, 1], -np.diff(faces))
        assert_allclose(field.escaped, [[2., faces[-1]], [0., 0.]])

    def test_radial_inward_crosses_cavity(self):
        # Half the photons hit the absorbing shell, cross the empty cavity
        # and traverse the same shell on the opposite side.
        field = transport([1., 3., 4.], [[.7], [0.]], [0.], [[0.], [1.]], rays=0)
        self.assertAlmostEqual(field.escaped[1, 0], .5*(1+np.exp(-2*.7*2)))
        self.assertAlmostEqual(.7*field.path[1, 0, 0], 1-field.escaped[1, 0])

    def test_isotropic_shell_illuminates_opaque_core(self):
        # The core subtends fraction (1-sqrt(1-(R/r)²))/2 of solid angle
        # at each emitting radius. Average that fraction over shell volume.
        R, a, b = 1., 2., 3.
        hit = .5*(1-((b*b-R*R)**1.5-(a*a-R*R)**1.5)/(b**3-a**3))
        field = transport([0., R, a, b], [[1.e8], [0.], [0.]], [0.],
                          [[0.], [0.], [1.]], rays=12)
        assert_allclose(field.path[1, 0, 0]*1.e8, hit, rtol=1.e-11)
        assert_allclose(field.escaped[1, 0], 1-hit, rtol=1.e-11)

    def test_homogeneous_sphere_convergence(self):
        # A uniform sphere of unit radius. At impact p the chord has length
        # 2u = 2 sqrt(1-p²). Average (1-exp(-2 tau u))/(2 tau u) over 3u² du.
        tau = np.array([.2, 1., 4., 1.e8])
        exact = .75/tau*(1 - (1 - (1+2*tau)*np.exp(-2*tau))/(2*tau**2))
        errors = []
        for rays in (1, 2, 4, 12):
            field = transport([0., 1.], [tau], np.zeros(4), [np.ones(4)], rays=rays)
            errors.append(np.max(abs(field.escaped[1]-exact)))
        self.assertTrue(np.all(np.diff(errors) < 0))
        assert_allclose(field.escaped[1], exact, rtol=1.e-12)

        # In a transparent sphere the mean distance to escape is 3R/4.
        R = 1.e20
        field = transport([0., R], [[0., 1.e-40]], [0., 0.], [[1., 1.]], rays=2)
        assert_allclose(field.path[1], .75*R, rtol=1.e-14)

    def test_grazing_rays_in_thin_emitting_layer(self):
        # For a transparent emitting shell, integrate L(p)^2 / 2 over
        # projected area and divide by shell volume. L is the chord length
        # inside the gas, excluding the cavity. Grazing rays matter greatly.
        b = 1.e20
        for thickness in (1.e-4, 1.e-8, 1.e-12):
            a = b * (1-thickness)
            D = (b-a)*(b+a)
            volume = 4*np.pi/3*(b-a)*(b*b+b*a+a*a)
            u = np.arcsinh(a/np.sqrt(D))
            exact = np.pi*D**2/volume * (1 + u + np.expm1(-4*u)/4)
            for rays, tolerance in ((2, 1.e-4), (4, 1.e-8)):
                field = transport([a, b], [[0.]], [0.], [[1.]], rays=rays)
                assert_allclose(field.path[1, 0, 0], exact, rtol=tolerance)

    def test_distributed_starlight(self):
        # Transparent uniform sphere. Distributed and point stars with
        # equal photon rates have different mean path lengths, 3R/4 and R.
        distributed = transport([0., 2.], [[0.]], [[1.]], [[2.]])
        point = transport([0., 2.], [[0.]], [1.], [[2.]])
        assert_allclose(distributed.path[:, 0, 0], [1.5, 3.])
        assert_allclose(point.path[:, 0, 0], [2., 3.])

        # Distinguish the sources even when each emits in several shells.
        x = [0., 1., 2.]
        k = np.array([[1., .1], [.5, .2]])
        stars, cooling = np.array([[2., 3.], [1., 0.]]), np.array([[0., 1.], [2., 4.]])
        for rays in (0, 2):
            field = transport(x, k, stars, cooling, rays=rays)
            combined = transport(x, k, [0., 0.], stars + cooling, rays=rays)
            assert_allclose(field.path.sum(axis=0), combined.path[1])
            assert_allclose(field.escaped + (k*field.path).sum(axis=1),
                            [stars.sum(axis=0), cooling.sum(axis=0)])

    def test_conservation_per_source_and_group(self):
        # Thin shocked layers, transparent and opaque groups, and a central hole.
        x = 1.e20*np.array([.2, .4, 1., 1.+1.e-11, 2.])
        tau = np.array([[0., 1.e-18, 3.2, 9.], [0., .2, 4., .01],
                        [0., .001, 1.e12, 5.], [0., .1, 0., 1.e-6]])
        k = tau / np.diff(x)[:, None]
        stars = 1.e51*np.arange(1., 5.)
        shells = 1.e49*np.arange(16.).reshape(4, 4)
        for rays in (0, 1, 3, 10):
            field = transport(x, k, stars, shells, rays=rays)
            self.assertTrue(np.all(field.path >= 0))
            self.assertTrue(np.all(field.escaped >= 0))
            assert_allclose(field.escaped + (k * field.path).sum(axis=1),
                            [stars, shells.sum(axis=0)], rtol=1.e-14)

    def test_invalid_inputs(self):
        for edges, k, stars, shells, rays in (
                ([2, 1], [[1]], [1], [[1]], 1),
                ([0, 1], [[1]], [1, 2], [[1]], 0),
                ([0, 1], [[-1]], [1], [[1]], 0),
                ([0, 1], [[1]], [1], [[np.nan]], 0),
                ([0, 1], [[1]], [1], [[1]], 1.2)):
            with self.assertRaises(ValueError):
                transport(edges, k, stars, shells, rays=rays)
