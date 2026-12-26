"""Independent integrals and power budgets for the photon sources."""
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import exp1

from rincewind.radiation.atoms import EV, K_B, THRESHOLD
from rincewind.radiation.spectra import Tabulated, blackbody, centers, free_free, groups


class Spectra(unittest.TestCase):
    def test_groups(self):
        edges = groups()
        np.testing.assert_array_equal(edges[[0, 4, 8]], THRESHOLD)
        self.assertEqual(edges[-1], 1.e3)
        np.testing.assert_allclose(centers(edges)/edges[:-1], edges[1:]/centers(edges))

    def test_planck_photons(self):
        edges = groups(1)
        T, Q = 4.e4, 1.e53
        spectrum = blackbody(edges, T, Q)
        f = lambda E: E**2/np.expm1(E*EV/(K_B*T))
        integrals = np.array([quad(f, a, b, epsabs=0., epsrel=1.e-12)[0]
                              for a, b in zip(edges[:-1], edges[1:])])
        np.testing.assert_allclose(spectrum/Q, integrals/integrals.sum(), rtol=1.e-12)
        self.assertAlmostEqual(spectrum.sum()/Q, 1., places=14)
        np.testing.assert_array_equal(blackbody(edges, T, 0.), 0.)

        # Group-center power should approach the continuous Planck integral.
        mean = quad(lambda E: E*f(E), edges[0], edges[-1])[0]/integrals.sum()
        error = [abs(centers(e) @ blackbody(e, T, 1.)/mean - 1.)
                 for e in (groups(4), groups(8))]
        self.assertLess(error[1], .3*error[0])

    def test_planck_limits(self):
        edges = groups(1)
        # In the Rayleigh-Jeans limit the photon density is proportional to E.
        weights = np.diff(edges**2)
        np.testing.assert_allclose(blackbody(edges, 1.e14, 1.), weights/weights.sum())
        # At 100 K even the H I edge is > 1000 kT. Normalization still works.
        self.assertAlmostEqual(blackbody(edges, 100., 1.)[0], 1.)

    def test_cooling_power(self):
        edges = groups()
        T = np.array([1.e4, 1.e6, 1.e8, 1.e9])
        L = np.array([1.e38, 2.e40, 5.e38, 0.])
        power = free_free(edges, T, L) * (EV*centers(edges))
        tail = np.exp(-EV*edges/(K_B*T[:, None]))
        np.testing.assert_allclose(power.sum(axis=1), L*(tail[:, 0]-tail[:, -1]), rtol=1.e-14)
        np.testing.assert_allclose(power/L.max(), -(L[:, None]/L.max())*np.diff(tail),
                                   rtol=1.e-12, atol=1.e-300)
        self.assertTrue(np.all(power.sum(axis=1) <= L))

    def test_cooling_photons_converge(self):
        # Power is exact in each group. Photon counts require energy refinement.
        T = 8.e5
        a, b = groups()[[0, -1]]*EV/(K_B*T)
        exact = (exp1(a)-exp1(b))/(K_B*T)
        error = [abs(free_free(groups(n), T, 1.).sum()/exact-1.) for n in (4, 8, 16)]
        self.assertLess(error[-1], 1.e-4)
        self.assertTrue(np.all(np.array(error[1:]) < .3*np.array(error[:-1])))

    def test_tabulated_power(self):
        bins = THRESHOLD
        table = Tabulated(bins, [1.e4, 1.e6], [[.2, 0.], [.4, .6]])
        L = np.array([10., 50., 20.])
        power = table(bins, [1.e4, 1.e5, 1.e6], L) * (EV*centers(bins))
        # At 1.e5 K each group carries 30% of the power and 40% is unmodeled.
        np.testing.assert_allclose(power, [[2., 0.], [15., 15.], [8., 12.]])
        np.testing.assert_allclose(L-power.sum(axis=1), [8., 20., 0.], atol=1.e-14)

    def test_table_range(self):
        bins = THRESHOLD
        f = [[.2, 0.], [.4, .6]]
        table = Tabulated(bins, [1.e4, 1.e6], f)
        with self.assertRaisesRegex(ValueError, "match"):
            table(bins*2., 1.e5, 1.)
        for T in (1.e3, 1.e8):
            with self.assertRaisesRegex(ValueError, "outside"):
                table(bins, T, 1.)
            np.testing.assert_array_equal(table(bins, T, 0.), 0.)
        table = Tabulated(bins, [1.e4, 1.e6], f, extend=True)
        power = table(bins, [1.e3, 1.e8], [1., 1.]) * (EV*centers(bins))
        np.testing.assert_allclose(power, f)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            groups(0)
        with self.assertRaises(ValueError):
            centers([20., 10.])
        with self.assertRaises(ValueError):
            blackbody(groups(), 0., 1.)
        with self.assertRaises(ValueError):
            free_free(groups(), [1.e6, 1.e5], [1., -1.])
        with self.assertRaises(ValueError):
            Tabulated(THRESHOLD, [1.e5, 1.e4], [[.2, .3], [.2, .3]])
        for row in ([.2], [.5, -.01], [.5, .51], [.2, np.nan]):
            with self.assertRaises(ValueError):
                Tabulated(THRESHOLD, [1.e5], [row])
