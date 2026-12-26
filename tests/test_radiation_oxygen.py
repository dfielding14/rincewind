"""Atomic, kinetic and transport checks for passive oxygen."""

import unittest

import numpy as np
from scipy.linalg import expm

from rincewind import radiation as rt
from rincewind.radiation import oxygen


class OxygenTests(unittest.TestCase):
    def test_photoionization(self):
        # Verner's phfit2.f, version 2. Cross sections in megabarns.
        below = np.nextafter(oxygen.THRESHOLD, 0.)
        np.testing.assert_array_equal(np.diag(oxygen.cross_sections(below)), 0.)
        mb = np.diag(oxygen.cross_sections(oxygen.THRESHOLD))*1.e18
        np.testing.assert_allclose(mb, [1.769734, 8.560065, 4.864237, 1.226717,
                                       .829461, .334049, .242863, .099164], rtol=1.e-5)
        # Include O VI K ionization. Return O I–V K separately for an Auger check.
        mb = oxygen.cross_sections(1000.)[:, 0]*1.e18
        np.testing.assert_allclose(mb, [.00544835, .00625876, .00689298, .00731553,
                                       .00764060, .12307517, .11227662, .06834433], rtol=1.e-6)
        inner = oxygen.cross_sections(1000., inner=True)
        self.assertTrue((inner[:5] > 0).all())
        np.testing.assert_array_equal(inner[5:], 0.)

    def test_published_cie_peaks(self):
        # Bryans, Landi & Savin (2009), Table 2. Evaluate on their 0.1-dex grid.
        logT = np.linspace(4., 8., 41)
        x = oxygen.equilibrium(10**logT)[:, 1:8]
        np.testing.assert_allclose(logT[x.argmax(axis=0)], [4.5, 4.9, 5.2, 5.4, 5.5, 5.9, 6.4])
        np.testing.assert_allclose(x.max(axis=0), [.981, .794, .664, .604, .233, .991, .469],
                                   atol=.012)
        # Gnat & Sternberg (2007), Table 2a, use a different ionization compilation.
        logT = np.linspace(5., 7., 201)
        x = oxygen.equilibrium(10**logT)[:, 5:8]
        np.testing.assert_allclose(logT[x.argmax(axis=0)], [5.467, 5.930, 6.380], atol=.03)
        np.testing.assert_allclose(x.max(axis=0), [.215, .994, .453], atol=.05)

    def test_stiff_limit(self):
        T = np.geomspace(1.e3, 10**8.5)
        photo = dict(photo=1.e6*oxygen.cross_sections(800.)[:, 0],
                     inner=1.e6*oxygen.cross_sections(800., inner=True)[:, 0])
        x = oxygen.step(T, 1., np.eye(9)[8], 1.e24, **photo)
        self.assertGreaterEqual(x.min(), 0.)
        np.testing.assert_allclose(x.sum(axis=1), 1., rtol=2.e-15)
        np.testing.assert_allclose(x, oxygen.equilibrium(T, **photo), atol=1.e-10)

    def test_auger(self):
        # One O IV K vacancy. With no further reactions the adopted
        # yields split the products into 0.96% O V and 99.04% O VI.
        x = oxygen.step(1.e5, 0., np.eye(9)[3], 1., inner=np.eye(8)[3])
        np.testing.assert_allclose(x[0, 3:6], [.5, .0048, .4952])

    def test_relaxation_time(self):
        # Slowest e-folding time times ne, Smith & Hughes (2010), Fig. 1.
        # Symmetrizing by detailed balance leaves the eigenvalues unchanged.
        T = 10.**np.array([5., 5.5, 6., 6.25, 6.5, 7.])
        slow = []
        for ion, rec in zip(*oxygen.rates(T)):
            upper = np.diag(np.sqrt(ion*rec), 1)
            matrix = upper + upper.T - np.diag(np.r_[ion, 0.] + np.r_[0., rec])
            slow.append(-1./np.linalg.eigvalsh(matrix)[-2])
        np.testing.assert_allclose(slow, [2.36e11, 2.89e11, 6.20e11, 6.75e11, 4.10e11, 4.24e10],
                                   rtol=.12)

    def test_transient(self):
        T, dt = 1.e5, 1.e10
        photo = 1.e9*oxygen.cross_sections(800.)[:, 0]
        inner = 1.e9*oxygen.cross_sections(800., inner=True)[:, 0]
        double = inner * [.9906, .9891, .9871, .9904, 1., 0., 0., 0.]
        ion, rec = oxygen.rates(T)
        Q = np.diag(ion[0]+photo+inner-double, -1) + np.diag(rec[0], 1)
        Q += np.diag(double[:-1], -2)
        Q -= np.diag(Q.sum(axis=0))
        start = np.eye(9)[3]
        exact = expm(Q*dt) @ start
        balanced = oxygen.equilibrium(T, photo=photo, inner=inner)[0]
        np.testing.assert_allclose(dt*Q @ balanced, 0., atol=1.e-13)
        errors = []
        for n in (32, 64, 128):
            x = start
            for _ in range(n):
                x = oxygen.step(T, 1., x, dt/n, photo=photo, inner=inner)[0]
            errors.append(np.max(abs(exact-x)))
        self.assertTrue(np.all(np.array(errors[:-1]) > 1.8*np.array(errors[1:])))
        self.assertLess(errors[-1], .004)

    def test_hydrogen_helium_field(self):
        # One static, nearly empty shell. A 120 eV photon can ionize O V
        # but cannot ionize O VI. Negligible recombination over this step.
        L = 1.e18
        units = rt.Units(L, 1.e8, 1.e-10*1.4*rt.M_H*L**3)
        volume = 4*np.pi*7./3
        P = 1.e4/units.temperature
        data = dict(t=[0., 1.], edges=[[1., 2.]]*2, U=[[[volume, 0., 1.5*P*volume, 0.]]]*2,
                    q=[[[1., 0., P, 0.]]]*2,
                    shell_radiated=[[0.]]*2, sonic=np.nan, source=[0., 0., 0.])
        gas = rt.evolve(data, units, [119., 121.], [1.e46], save_flux=True)
        x = oxygen.evolve(data, gas, initial=np.eye(9)[4])
        a = units.time*gas["flux"][0, 0, 0, 0]*oxygen.cross_sections(gas["energy"])[4, 0]
        self.assertEqual(x.shape, (2, 1, 9))
        np.testing.assert_allclose(x[1, 0, 4:6], [1/(1+a), a/(1+a)], rtol=1.e-8)
        del gas["flux"]
        with self.assertRaisesRegex(ValueError, "save_flux"):
            oxygen.evolve(data, gas)

    def test_invalid_rates(self):
        for T in (0., 1.e2, 1.e9, np.nan):
            with self.assertRaises(ValueError):
                oxygen.rates(T)
        with self.assertRaises(ValueError):
            oxygen.equilibrium(1.e4, ne=0.)
        with self.assertRaises(ValueError):
            oxygen.step(1.e4, .1, np.ones(9), 1.)
