"""Energy provenance and scale dependence of cloud-driven stirring."""

import unittest

import jax
import numpy as np

from rincewind.feedback import Wake


class WakeTest(unittest.TestCase):
    def test_drag_energy_at_finite_impulse(self):
        # Apply a finite impulse to two masses in several moving frames.
        hot, cold = 3., 2.
        v = np.array([4., 17., -6.])
        u = v - np.array([3., 3., -3.])
        impulse = np.sign(v-u)*1.5
        vh, vc = v-impulse/hot, u+impulse/cold
        spent = .5*(hot*(v**2-vh**2) + cold*(u**2-vc**2))
        slip = .5*(v + vh - u - vc)
        wake = Wake(fraction=.7, length=2.)
        gain = jax.jit(wake.source)(5., slip, 0., impulse)
        np.testing.assert_allclose(gain[:, 0], .7*spent)
        np.testing.assert_allclose(gain[:, 1], 10.*gain[:, 0])

    def test_shed_mass_and_class_weights(self):
        # Completely inelastic capture of S by hot gas of mass M.
        hot = 5.
        shed = np.array([1., 3.])
        slip = np.array([2., -2.])
        donor_slip = np.sqrt(hot/(hot+shed))*slip
        spent = .5*hot*shed/(hot+shed)*slip**2
        gain = Wake(fraction=1.).source(4., donor_slip, shed, 0.)
        np.testing.assert_allclose(gain[:, 0], spent)

        # Two classes in one cell. Weight the driving radius by injected energy.
        gain = Wake().source(np.array([1., 3.]), 1., 0., np.array([2., 6.]))
        np.testing.assert_allclose(gain.sum(0), [4., 10.])
        # A slip reversal cannot extract preexisting eddy energy.
        np.testing.assert_array_equal(Wake().source(1., 1., 0., -1.), 0.)
        np.testing.assert_array_equal(Wake(fraction=0.).source(1., 2., 3., 4.), 0.)

    def test_separate_power_fractions(self):
        ram = Wake(fraction=.5, shed_fraction=0.)
        shed = Wake(fraction=0., shed_fraction=1.)
        self.assertEqual(ram.energy(2., 10., 1.), 1.)
        self.assertEqual(shed.energy(2., 10., 1.), 20.)
        # Reversed drag work limits the total power available to eddies.
        self.assertEqual(shed.energy(2., 10., -1.), 18.)
        self.assertEqual(ram.energy(2., 10., -1.), 0.)

    def test_eddy_drives_comoving_clouds(self):
        wake = Wake()
        K, KL = wake.source(8., 2., 0., 4.)
        # One gas reservoir of mass 2. The smaller cloud sees half the rms.
        radius = np.array([[1.], [8.], [16.]])
        shear = np.array([0., 2.])/radius
        mix = jax.jit(wake.mixing)(radius, shear, K/2., KL/K)
        expected = np.hypot(np.array([[.5], [1.], [1.]]), [0., 2.])
        np.testing.assert_allclose(radius*mix, expected)
        np.testing.assert_array_equal(wake.mixing(radius, shear, 0., 0.), shear)
        np.testing.assert_array_equal(Wake(entrainment=0.).mixing(radius, shear, K/2., KL/K), shear)

    def test_parameters(self):
        for name, bad in (("fraction", 1.01), ("fraction", np.nan), ("shed_fraction", -.1),
                          ("entrainment", -1.), ("length", 0.), ("length", np.inf)):
            with self.assertRaisesRegex(ValueError, name):
                Wake(**{name: bad})
