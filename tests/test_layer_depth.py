"""Thickness limits for radiating surfaces under shear."""

import unittest
import numpy as np

from rincewind import layer_depth, shear


class LayerDepthTest(unittest.TestCase):
    def test_reject_unsupported_tables(self):
        with self.assertRaisesRegex(ValueError, "two enthalpy knots"):
            layer_depth.capacity([0.], 1., 0., 1., 0.)
        for h, loss in [([0., 0., 1.], 1.), ([0., 1.], [1., -1.]),
                        ([0., 1.], [np.nan, 1.]), ([.1, 1.], 1.)]:
            self.assertEqual(layer_depth.capacity(h, loss, 0., 1., 0.), 0.)

    def test_constant_power(self):
        h = np.geomspace(1., 100., 40)
        L = 2.
        speed = np.array([0., 1., 3.])
        energy = 6.+.5*speed**2
        for beta in [0., .3, .9]:
            cost = layer_depth.capacity(h, L, 2., 8., speed, beta)
            # A slab of unit depth loses exactly L per area per time.
            np.testing.assert_allclose(cost, L/((1.-beta)*energy), rtol=2.e-10)

    def test_gap_in_cooling(self):
        h = [0., .01, .03, 1.]
        L = [0., 0., 2., 2.]
        self.assertEqual(layer_depth.capacity(h, L, 0., 1., 0.), 0.)
        self.assertGreater(layer_depth.capacity(h, L, 0., 1., 0., .2), 0.)
        self.assertEqual(layer_depth.capacity(h, 0., 0., 1., 0., .2), 0.)

        # A dark first half followed by loss proportional to h - d.
        # The exact profile there is d + beta*sinh(4*(Y-.5))/4.
        beta = 1./(.5+np.sinh(2.)/4.)
        d = .5*beta
        j = layer_depth.capacity([0., d, 1.], [0., 0., 1.-d], 0., 1., 0., beta)
        self.assertGreater(j, 0.)
        self.assertLessEqual(j, 1./8.)

    def test_heated_limit_between_knots(self):
        k = np.linspace(0., .45, 201)
        for beta in [0., .77, np.nextafter(1., 0.)]:
            # Unit loss, unit incident energy, and total radiated flux
            # (1-beta)*j. Be careful subtracting terms close to unity.
            j = layer_depth.capacity([-.2, .11, .23, .67, 1.15], 1.,
                                     0., 1.-k, np.sqrt(2.*k), beta)
            np.testing.assert_allclose((1.-beta)*j, 1., rtol=1.e-12)

        # With no shear the enthalpy cannot exceed the straight
        # chord. Integrate the loss on that chord against 1-Y.
        d = .99999
        h = np.r_[0., np.linspace(d, 1., 3)]
        beta = np.nextafter(1., 0.)
        j = layer_depth.capacity(h, np.maximum(0., h-d), 0., 1., 0., beta)
        self.assertLessEqual((1.-beta)*j, (1.-d)**3/3.)

    def test_branch_independent(self):
        h = np.geomspace(1., 100., 80)
        rho = 1./h
        L = rho**2 * (1.+(h-3.)**2/(h+1.))
        for slip in (0., 1., 6.):
            params = dict(cold=1.05, hot=7., slip=slip)
            j = layer_depth.capacity(h, L, beta=.03, **params)
            layers = shear.layers(h, rho, L, to_cloud=.03, **params)
            self.assertTrue(layers)
            for profile in layers:
                self.assertLessEqual(j*profile.time/(2.*profile.hot_density), 1.+1.e-10)
