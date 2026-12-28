"""Transparent moments at a point and on either side of a bright shell."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad

from rincewind.radiation.moments import thin_moments


class ThinMoments(unittest.TestCase):
    def test_center_surface_and_far_field(self):
        R = 6.e20
        L = np.array([1.e49, 2.e49])
        J, H = thin_moments([0., R], [L], [0., R, 1.e7*R])
        unit = L/(4*np.pi*R)**2
        assert_allclose(J, np.outer([3., 1.5, 1.e-14], unit), rtol=1.e-14)
        assert_allclose(H, np.outer([0., 1., 1.e-14], unit), rtol=1.e-14)

    def test_thin_shell(self):
        a = 1.e20
        b = a*(1.+1.e-12)
        J, H = thin_moments([a, b], [(4*np.pi*a)**2], [0., a, b, 2*a])
        grazing = .5*(1.+np.log(2*a/(b-a)))
        assert_allclose(J, [1., grazing, grazing, np.log(3.)/4], rtol=1.e-11)
        assert_allclose(H, [0., 0., 1., .25], rtol=1.e-11)

    def test_chords_in_hollow_sphere(self):
        edges = np.array([.3, .9, 1., 2.])
        j = [2., .4, 1.]  # volume emissivity per steradian
        L = 16*np.pi**2 / 3 * np.diff(edges**3) * j
        for r in [.1, .3, .8, .95, 1., 2., 2.1]:
            # Pair opposite rays. Their sum traces a full chord.
            # Their difference comes only from radii interior to r.
            def ray(mu, radial):
                z = np.sqrt(np.maximum(edges**2 - r*r*(1-mu*mu), 0.))
                if radial:
                    z = mu*np.minimum(z, r*mu)
                return np.diff(z) @ j

            tangent = np.sqrt(1-(edges[edges < r]/r)**2)
            exact = [quad(ray, 0., 1., args=(m,), points=tangent, epsabs=1.e-12,
                          epsrel=1.e-12)[0] for m in (False, True)]
            assert_allclose(thin_moments(edges, L, r), exact, rtol=1.e-10, atol=1.e-13)

    def test_invalid_inputs(self):
        for edges, rates, point in (([1, 1], [1], 0), ([0, 1], [2, 3], 1),
                                    ([0, 1], [-1], 2), ([0, 1], [1], np.nan)):
            with self.assertRaises(ValueError):
                thin_moments(edges, rates, point)
