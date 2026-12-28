"""Independent drift–jump identities and thermal limits for grains."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import trapezoid
from scipy.special import exp1, zeta

from rincewind.dust import stochastic as grain
from rincewind.radiation.atoms import EV, K_B


class StochasticGrains(unittest.TestCase):

    def test_charge_and_energy(self):
        # Two states with asymmetric switching and different cooling times.
        r = np.zeros((2, 2, 3))
        h = np.array([0., 1., 2.]) * EV
        r[0, 1, 1] = .8
        r[1, 0, 2] = 1.2
        weight = np.array([.6, .4])
        G = np.array([[-.8, .8], [1.2, -1.2]])
        C = np.diag([1., 2.])
        # The continuous process has exact state-resolved energy moments.
        first = np.linalg.solve(C - G.T, (r @ h).T @ weight)
        second = np.linalg.solve(2*C - G.T, (r @ h**2).T @ weight + 2*(r @ h).T @ first)
        errors = []
        for n in (64, 256):
            E = EV*np.expm1(np.linspace(0., np.log(41.), n))
            L = E[:, None]*C.diagonal()
            p = grain.joint_probability(E, L, h, r)
            assert_allclose(p.sum(0), weight, rtol=1.e-12)
            assert_allclose(E @ p, first, rtol=1.e-10)
            errors.append(np.max(abs(E**2 @ p / second - 1.)))
        self.assertLess(errors[1], .02)
        self.assertLess(errors[1], errors[0]/3)

        # Separate heat and charge events. The charge fractions and total
        # power match, but the power emitted in each charge state changes.
        r[0, 1, 0] = r[0, 0, 1] = r[0, 1, 1]
        r[0, 1, 1] = 0.
        q = grain.joint_probability(E, L, h, r)
        assert_allclose(q.sum(0), weight)
        assert_allclose((q*L).sum(), (p*L).sum())
        self.assertGreater((q*L).sum(0)[0], 1.15*(p*L).sum(0)[0])

    def test_charge_boundaries(self):
        E = np.arange(5)*EV
        L = E[:, None]*[1., 2.]
        r = np.array([[[0.], [.1]], [[.2], [0.]]])
        cold = grain.joint_probability(E, L, 0., r)
        assert_allclose(cold[0], [2/3, 1/3])
        assert_allclose(cold[1:], 0.)
        with self.assertRaisesRegex(ValueError, "upper limit"):
            grain.joint_probability(E, L, 6*EV, r)
        with self.assertRaisesRegex(ValueError, "reach"):
            grain.joint_probability(E, L, EV, r*0.)
        r[0, 1] = 0.  # Only the first charge state is permanent.
        p = grain.joint_probability(E, L, EV, r)
        assert_allclose(p[0], [1., 0.])
        assert_allclose(p[1:], 0.)
    def test_linear_cooling(self):
        # Exponentially decaying Poisson shots have a known Laplace transform.
        h = np.array([1., 3.23, 1., .17])*EV
        r = np.array([1., .4, .1, 1.6])
        mean, variance = r @ h, r @ h**2 / 2
        s = 2/mean
        exact = np.exp(-r @ (np.euler_gamma + np.log(s*h) + exp1(s*h)))
        errors = []
        for n in (100, 200):
            E = 38.*EV * np.linspace(0., 1., n+1)**1.7
            p = grain.probability(E, E, h, r)
            self.assertTrue((p >= 0).all())
            assert_allclose(p.sum(), 1.)
            assert_allclose(p @ E, mean, rtol=1.e-12)
            assert_allclose(p @ (E-mean)**2, variance, rtol=1.e-8)
            errors.append(abs(p @ np.exp(-s*E)/exact - 1.))
        self.assertLess(errors[1], 3.e-4)
        self.assertLess(errors[1], .3*errors[0])

    def test_ground_state_and_boundary(self):
        E = np.r_[0., np.geomspace(1.e-3, 20., 80)]
        L = 3.*(E > 0)
        # A grain cooling at constant speed rests at zero between excursions.
        p = grain.probability(E, L, 1., 1.)
        assert_allclose(p[0], 2./3, rtol=1.e-9)
        assert_allclose(p @ E, .25, rtol=2.e-6)
        assert_allclose(grain.probability(E, L, 1., 0.), E == 0)
        with self.assertRaisesRegex(ValueError, "upper limit"):
            grain.probability(E, L, 30., .01)

    def test_many_small_hits(self):
        # The width is resolved even though each photon is smaller than a bin.
        E = np.arange(401.)
        L = (E/200.)**2
        p = grain.probability(E, L, .4, 2.5)
        assert_allclose(p @ L, 1., rtol=1.e-12)
        # E² balance gives 2 Cov(E,L) = sum r h² for any cooling law.
        assert_allclose(2*p @ ((E-p@E)*(L-1.)), .4, rtol=1.e-6)

    def test_thermal_limits(self):
        T = np.array([0., 1., 1.e9])
        for material in ("silicate", "graphite"):
            E = grain.bulk_energy(T, 102, material)
            self.assertEqual(E[0], 0.)
            assert_allclose(E[-1], 300*K_B*T[-1], rtol=1.e-6)
        # Low-temperature graphite energy goes as T³ in both 2D Debye branches.
        assert_allclose(E[1], 100*4*zeta(3)*K_B*(863.**-2 + 2*2504.**-2), rtol=1.e-9)
        q = grain.pah_modes(24, 12)
        self.assertEqual(len(q), 3*36-6)
        assert_allclose(q[0], grain.H*grain.C*600/np.sqrt(44))
        assert_allclose(grain.mode_energy(q[0]/(K_B*np.log(2.)), q[:1]), q[:1])

    def test_emitted_spectrum(self):
        # A grey sphere emits from four times its absorbing area.
        nu = np.geomspace(1.e9, 1.e16, 300)
        area = np.full_like(nu, 1.e-14)
        T = np.r_[0., np.geomspace(2., 800., 100)]
        spectrum = grain.emissivity(T, nu, area)
        L = trapezoid(nu*spectrum, np.log(nu))
        assert_allclose(L, 4*area[0]*5.670374419e-5*T**4, rtol=1.e-6)
        E = grain.bulk_energy(T, 1000, "silicate")
        p = grain.probability(E, L, 6.*EV, 1.e-3)
        assert_allclose(trapezoid(nu*(p @ spectrum), np.log(nu)), 6.e-3*EV)
        self.assertGreater(np.sqrt(p @ T**2), 1.1*(p @ T))
        limited = grain.emissivity(T, nu, area, energy=E)
        assert_allclose(limited, np.where(E[:, None] >= grain.H*nu, spectrum, 0.))
