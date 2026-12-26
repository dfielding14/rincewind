"""Reaction and radiation limits with known solutions."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.radiation import EV, equilibrium, rates, step
from rincewind.radiation.ionization import volumes


def dark_H(temperature, x, dt):
    """One hydrogen nucleus per cubic centimeter."""
    return step([0., 1.e18], [1.], [temperature], x, dt, [14.], [0.], [[0.]], helium=0.)


class Ionization(unittest.TestCase):
    def test_impact_and_charge_dependent_recombination(self):
        # dx/dt = nH*x*[C*(1-x) - alpha*x], where x = n(H+)/nH.
        T = 2.e4
        C, alpha = [coef[0, 0] for coef in rates(T)]
        eq = C/(C+alpha)
        x0 = .1
        exact = eq/(1 + (eq/x0-1)*np.exp(-1.))
        errors = []
        for m in (8, 16, 32):
            x = [[1-x0, x0, 1., 0., 0.]]
            for _ in range(m):
                x = dark_H(T, x, 1/(C*m))["fractions"]
            errors.append(abs(x[0, 1]-exact))
        assert_allclose(np.array(errors[1:])/errors[:-1], .5, atol=.03)

    def test_electron_seed_in_hot_gas(self):
        # Exactly zero charge is stationary. An arbitrarily small electron
        # seed permits collisional ionization. Do not converge on zero early.
        dt = 1.e3/rates(1.e5)[0][0, 0]
        neutral = [[1., 0., 1., 0., 0.]]
        assert_allclose(dark_H(1.e5, neutral, dt)["fractions"], neutral, atol=0)
        s = dark_H(1.e5, equilibrium(1500.), dt)
        self.assertGreater(s["fractions"][0, 1], .99)

    def test_stiff_cooling_with_recombination_lag(self):
        # Drop the gas temperature suddenly without changing the ion fractions.
        # At 1000 K the impact term is negligible. The positive implicit root
        # is x = 2 / (1 + sqrt(1 + 4*alpha*nH*dt)).
        T = 1000.
        alpha = rates(T)[1][0, 0]
        for t in (.1, 1.e8):
            s = dark_H(T, [[0., 1., 1., 0., 0.]], t/alpha)
            self.assertEqual(s["steps"], 1)
            assert_allclose(s["ne"], 2/(1+np.sqrt(1+4*t)), rtol=1.e-8)
            self.assertGreater(s["ne"][0], equilibrium(T)[0, 1])

    def test_cie_is_stationary(self):
        T = np.geomspace(1.e3, 1.e8, 15)
        x = equilibrium(T)
        s = step(np.arange(len(T)+1)*1.e19, np.ones(len(T)), T, x, 1.e15,
                 [20.], [0.], np.zeros((len(T), 1)))
        assert_allclose(s["fractions"], x, rtol=1.e-11, atol=1.e-300)

    def test_saturated_absorption(self):
        # One opaque cell. Almost every 14 eV photon hits H I. Backward
        # Euler gives x + alpha*nH*dt*x^2 = Q*dt/N_H.
        R = 1.e21
        N = 4*np.pi/3*R**3
        T = 5000.
        dt = .1/rates(T)[1][0, 0]
        s = step([0., R], [1.], [T], [[1., 0., 1., 0., 0.]], dt,
                 [14.], [.3*N/dt], [[0.]], helium=0.)
        self.assertEqual(s["steps"], 1)
        x = s["fractions"][0, 1]
        assert_allclose(x + .1*x*x, .3, rtol=1.e-8)
        assert_allclose(s["heat"].sum(), .3*N*.4*EV, rtol=1.e-12)

    def test_stromgren_sphere(self):
        # Case A, static pure H, thin front approximation. In a medium
        # with nH=1 the ionized volume is Q*t_rec*(1-exp(-t/t_rec)).
        Q, T = 1.e50, 5.e3
        t_rec = 1/rates(T)[1][0, 0]
        radius = (3*Q*t_rec/(4*np.pi))**(1/3)
        n = 96
        edges = np.linspace(0., 1.25*radius, n+1)
        x = np.tile([1., 0., 1., 0., 0.], (n, 1))
        for i in range(24):
            s = step(edges, np.ones(n), np.full(n, T), x, t_rec/24,
                     [14.], [Q], np.zeros((n, 1)), helium=0.)
            x = s["fractions"]
            expected = (-np.expm1(-(i+1)/24))**(1/3)
            measured = (volumes(edges) @ x[:, 1] / (Q*t_rec))**(1/3)
            assert_allclose(measured, expected, rtol=.01)

    def test_charge_after_many_reactions_per_atom(self):
        T, nH = 1.e4, 1.e4
        edges = np.array([1.e20, 1.01e20])
        x = equilibrium(T)
        s = step(edges, [nH], [T], x, 3.15e13, [30.], [1.e56], [[0.]])
        V = volumes(edges)[0]
        net = s["photoionized"].sum() + s["collisional"].sum() - s["recombined"].sum()
        electrons = (s["fractions"]-x) @ [0., 1., 0., .1, .2]
        assert_allclose(net/(nH*V), electrons, atol=2.e-8, rtol=0)
