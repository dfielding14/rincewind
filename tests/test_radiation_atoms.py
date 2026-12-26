"""Independent atomic data and detailed balance for the H/He network."""

import unittest

import numpy as np

from rincewind.radiation.atoms import THRESHOLD, cross_sections, equilibrium, rates


class AtomicData(unittest.TestCase):
    def test_photoionization_edges(self):
        below = np.nextafter(THRESHOLD, 0.)
        np.testing.assert_array_equal(np.diag(cross_sections(below)), 0.)
        # Hydrogenic threshold values (6.30/Z² Mb) and measured He I.
        sigma = np.diag(cross_sections(THRESHOLD))
        np.testing.assert_allclose(sigma/1.e-18, [6.30, 7.40, 6.30/4], rtol=.01)
        with self.assertRaises(ValueError):
            cross_sections(51.e3)

    def test_helium_against_measurements(self):
        # Samson et al. (1994), Table 1. https://www.pa.uky.edu/~verner/dima/photo/he.dat
        sigma = cross_sections([25., 30., 40., 50.])
        np.testing.assert_allclose(sigma[1]/1.e-18, [7.21, 5.38, 3.16, 2.02], rtol=.01)

    def test_rates(self):
        # Reference evaluations of the published fits. At 10^6 K the
        # dielectronic contribution to He+ recombination is 1.011e-12 cm³/s.
        ci, rec = rates([1.e4, 1.e5, 1.e6])
        np.testing.assert_allclose(ci[1], [3.9631e-9, 4.7927e-10, 3.1456e-12], rtol=2.e-5)
        np.testing.assert_allclose(rec[0], [4.1923e-13, 4.8394e-13, 2.1880e-12], rtol=2.e-5)
        np.testing.assert_allclose(rec[2, 1], 1.0275e-12, rtol=2.e-5)
        # Hydrogenic scaling, Verner & Ferland (1996), Eq. 5.
        T = np.geomspace(1.e3, 1.e8)
        np.testing.assert_allclose(rates(T)[1][:, 2], 2*rates(T/4)[1][:, 0], rtol=.02)

    def test_collisional_balance(self):
        T = np.geomspace(10., 1.e9)
        ci, rec = rates(T)
        f = equilibrium(T)
        self.assertTrue(np.all(f >= 0.))
        np.testing.assert_allclose(f[:, :2].sum(axis=1), 1., rtol=1.e-15)
        np.testing.assert_allclose(f[:, 2:].sum(axis=1), 1., rtol=1.e-15)
        np.testing.assert_allclose(ci*f[:, [0, 2, 3]], rec*f[:, [1, 3, 4]],
                                   rtol=1.e-15, atol=1.e-300)
        np.testing.assert_array_equal(f[0], [1., 0., 1., 0., 0.])
        self.assertTrue(np.all(f[-1, [1, 4]] > .99))
        np.testing.assert_array_equal(equilibrium(T, nH=.02, photo=0.), f)

    def test_hydrogen_photoionization_balance(self):
        # At 100 K impact ionization is negligible. Solve
        # photo*(1-x) = alpha*nH*x² for the ionized fraction x.
        nH = .03
        T = np.full(4, 100.)
        photo = np.zeros((4, 3))
        photo[:, 0] = [1.e-100, 1.e-16, 1.e-12, 1.e-6]
        a = rates(T)[1][:, 0]*nH/photo[:, 0]
        x = 2/(1+np.sqrt(1+4*a))
        f = equilibrium(T, nH=nH, photo=photo, helium=0.)
        np.testing.assert_allclose(f[:, 1], x, rtol=1.e-13)
        np.testing.assert_allclose(f[:, 0], a*x*x, rtol=1.e-13)

    def test_helium_supplies_electrons(self):
        T = [100., 1.e4, 2.e4, 1.e6]
        nH = np.array([2., .7, .001, .05])
        photo = np.array([1.e-12, 2.e-12, 3.e-13])
        f = equilibrium(T, nH=nH, photo=photo, helium=.08)
        ne = (nH*(f[:, 1] + .08*(f[:, 3]+2*f[:, 4])))[:, None]
        ci, rec = rates(T)
        np.testing.assert_allclose(f[:, [0, 2, 3]]*(ne*ci+photo),
                                   f[:, [1, 3, 4]]*ne*rec, rtol=1.e-14)
        np.testing.assert_allclose(f[:, :2].sum(axis=1), 1., rtol=1.e-15)
        np.testing.assert_allclose(f[:, 2:].sum(axis=1), 1., rtol=1.e-15)

    def test_invalid_inputs(self):
        for x in ([], [0., 1.], -1., np.nan, np.inf, [[1.]]):
            for fn in (rates, cross_sections):
                with self.assertRaises(ValueError):
                    fn(x)
        for nH, photo in [(None, 1.), (0., 0.), (1., -1.), (1., np.nan)]:
            with self.assertRaises(ValueError):
                equilibrium(1.e4, nH=nH, photo=photo)
