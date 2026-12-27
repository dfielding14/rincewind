"""Check the cgs inflow against the steady Euler equations and an independent H balance."""

import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import brentq

from rincewind.physics import GAMMA
from rincewind.radhydro import Wind, hydrogen, solar_cooling
from rincewind.radhydro.inflow import cooling_flow
from rincewind.radiation.atoms import K_B, M_H


PC = 3.086e18
VC = 130.e5
INNER, OUTER = 10*PC, 2.e4*PC


def equilibrium(net, T):
    def rate(values):
        return np.interp(np.log10(T), net.logT, values)

    impact = rate(net.impact[:, 0])
    x = impact/(impact+rate(net.alpha[:, 1]))
    theta = K_B*T*(1+x)/M_H
    loss = x*((1-x)*rate(net.power[:, 0])+x*rate(net.power[:, 1]))
    return theta, loss


class SonicInflow(unittest.TestCase):
    def test_evolving_tabulated_inflow(self):
        # H sets the pressure. A prescribed solar curve tests the coupling
        # to an independent loss table with a sharp cooling layer.
        R = 200*PC
        edges = np.r_[np.geomspace(INNER, R, 49)[:-1], np.geomspace(R, OUTER, 75)]
        net, curve = hydrogen(), solar_cooling()
        for S in (.1, 10.):
            flow, mdot = cooling_flow(INNER, OUTER, VC, S*R, net, curve)
            w = Wind(edges, R, net, mode="cie", cie_curve=curve, reservoir=flow,
                     potential=lambda r: VC**2*(np.log(r/OUTER)-1.), annuli=4)
            s = w.advance(w.initial_flow(flow), .3*3.15576e13)
            q = w.profile(s)
            rate = -4*np.pi*q["radius"]**2*q["density"]*q["velocity"]
            assert_allclose(rate/mdot, 1., atol=.012)
            assert_allclose(s.boundary[:, 0]/(mdot*s.time), [1., -1.], atol=.01)
            self.assertLess(abs(w.residuals(s)["energy"])/(mdot*VC**2*s.time), 1.e-9)

    def test_solar_loss_and_sonic_point(self):
        # Use H for an independently invertible equation of state.
        net = hydrogen()
        for model, rs in (("gnat", 20*PC), ("cloudy", 2.e3*PC)):
            T, L = solar_cooling(model)
            profile, mdot = cooling_flow(INNER, OUTER, VC, rs, net, (T, L))
            r = np.r_[rs, np.geomspace(1.01*INNER, .99*OUTER, 80)]
            rho, v, p = profile(r).T
            assert_allclose(-4*np.pi*r*r*rho*v, mdot, rtol=1.e-14)
            mach = -v/np.sqrt(GAMMA*p/rho)
            assert_allclose(mach[0], 1., rtol=1.e-14)
            self.assertTrue(np.all(mach[r < rs] > 1.))
            self.assertTrue(np.all(mach[r > rs] < 1.))
            d, u, pressure = profile(OUTER)
            assert_allclose(.5*u*u + GAMMA/(GAMMA-1)*pressure/d, VC**2, rtol=1.e-9)

            temp = [brentq(lambda t: equilibrium(net, t)[0]-a, 1.e3, 1.e7) for a in p/rho]
            loss = np.interp(np.log10(temp), np.log10(T), L)*(rho/M_H)**2
            heat = 4*np.pi*r**3*loss/mdot
            assert_allclose((GAMMA-1)*heat[0], 2*v[0]**2-VC**2, rtol=1.e-7)

            # Derivatives per ln r in the momentum and Bernoulli equations.
            h = 1.e-5
            lo, hi = profile(np.exp([[-h], [h]])*r)
            kinetic = (hi[:, 1]**2 - lo[:, 1]**2)/(4*h)
            force = (hi[:, 2]-lo[:, 2])/(2*h*rho)
            enthalpy = GAMMA/(GAMMA-1)*(hi[:, 2]/hi[:, 0]-lo[:, 2]/lo[:, 0])/(2*h)
            assert_allclose(kinetic+force, -VC**2, rtol=1.e-5)
            assert_allclose(kinetic+enthalpy+VC**2, heat, rtol=1.e-4)

    def test_native_loss_and_isothermal_core(self):
        net, rs = hydrogen(), 2.e3*PC
        profile, mdot = cooling_flow(INNER, OUTER, VC, rs, net)
        rho, v, p = profile(rs)
        T = brentq(lambda t: equilibrium(net, t)[0]-p/rho, 1.e4, 1.e7)
        loss = (rho/M_H)**2*equilibrium(net, T)[1]
        assert_allclose((GAMMA-1)*4*np.pi*rs**3*loss/mdot, 2*v**2-VC**2, rtol=1.e-7)
        r = np.geomspace(INNER, 50*PC, 25)
        rho, v, p = profile(r).T
        theta = equilibrium(net, 1.e4)[0]
        assert_allclose(p/rho, theta, rtol=1.e-12)
        # Integrated isothermal momentum equation, retaining supersonic inertia.
        constant = .5*v*v-theta*np.log(-v/VC)+(VC**2-2*theta)*np.log(r/INNER)
        assert_allclose(constant, constant[0], rtol=1.e-9)
        with self.assertRaisesRegex(ValueError, "outside"):
            profile([0., INNER])

    def test_short_halo(self):
        with self.assertRaisesRegex(ValueError, "Bernoulli|sonic point"):
            cooling_flow(INNER, OUTER, VC, .99*OUTER, hydrogen(), solar_cooling())

    def test_unresolved_cooling_peak(self):
        # A cubic interpolant can go negative despite positive inputs.
        def narrow_peak(net, T):
            loss = np.ones_like(T)
            loss[3] = 100.
            return K_B*T/M_H, loss

        with patch("rincewind.radhydro.inflow._cie", narrow_peak):
            with self.assertRaisesRegex(ValueError, "between temperature samples"):
                cooling_flow(INNER, OUTER, VC, 20*PC, hydrogen())
