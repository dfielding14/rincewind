"""Bolometric balance, thermal exchange and absolute infrared flux."""

import unittest

import jax
import numpy as np
from scipy.constants import c, h, k, parsec, sigma
from scipy.integrate import simpson

from dust_inputs import plasma
from rincewind.dust.infrared import emission, emission_opacity, equilibrate, temperature
from rincewind.dust.model import grains, mixture

P24 = 1642.768301917  # erg/s/g at 24 K for the default opacity


class Infrared(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mixture(plasma(), sizes=1)

    def test_integrated_spectrum(self):
        m = self.model
        g = grains(m, np.array([[2., 1.], [12., 6.], [2., 1.]])*1.e35)
        power = np.array([1.e38, 6.e38, 1.e42])
        nu = np.geomspace(1.e7, 3.e14, 513)
        spectrum = jax.jit(emission)(m, g, power, nu)
        np.testing.assert_allclose(simpson(nu*spectrum, x=np.log(nu)), power, rtol=1.e-11)
        T = temperature(m, g, power)
        np.testing.assert_allclose(T/T[0], [1., 1., 1.e4**(1./(4+m.ir_beta))], rtol=1.e-13)
        np.testing.assert_allclose(spectrum[1], 6*spectrum[0], rtol=1.e-11, atol=1.e-300)
        kappa = m.ir_kappa*(nu*5.e-4/c)**m.ir_beta
        mean = simpson(kappa*nu*spectrum, x=np.log(nu))/power
        np.testing.assert_allclose(emission_opacity(m, T), mean, rtol=1.e-11)

    def test_greybody(self):
        m = self.model._replace(ir_beta=0., ir_kappa=3.)
        g = grains(m, np.array([1.e36, 0.]))
        power = 4*(sigma*1.e3)*41.**4*m.ir_kappa*1.e36
        np.testing.assert_allclose(temperature(m, g, power), 41., rtol=1.e-10)

    def test_spire_flux(self):
        # Roussel et al. (2010, §§2–3) global mass and temperature. Compare in SI.
        m = self.model
        mass = 4.5e6*1.989e33
        distance = 3.9e6*parsec  # m
        g = grains(m, np.array([mass, 0.]))
        nu = c/(np.array([250., 350., 500.])*1.e-6)
        flux = emission(m, g, P24*mass, nu)/(4*np.pi*(100*distance)**2)*1.e23
        B = 2*h*nu**3/c**2 / np.expm1(h*nu/(k*24.))
        expected = .18*(nu/nu[-1])**1.95 * (mass*1.e-3)*B/distance**2 * 1.e26
        np.testing.assert_allclose(flux, expected, rtol=1.e-11)
        self.assertAlmostEqual(float(flux[-1]), 15.26, places=2)

    def test_dark_cells_and_planck_limits(self):
        m = self.model
        g = grains(m, np.array([[1., 0.], [1., 0.], [0., 0.]]))
        p = np.array([1.e3, 0., 0.])
        heat, ir = equilibrate(m, g, p, 0., 0.)
        np.testing.assert_array_equal(heat, 0.)
        np.testing.assert_array_equal(ir, p)
        L = emission(m, g, ir, np.array([0., 1., 2., 1.e100]))
        np.testing.assert_array_equal(temperature(m, g, ir)[1:], 0.)
        np.testing.assert_array_equal(L[1:], 0.)
        np.testing.assert_array_equal(L[0, ::3], 0.)
        np.testing.assert_allclose(L[0, 2]/L[0, 1], 2**(2.+m.ir_beta), rtol=1.e-11)

    def test_signed_equilibrium(self):
        m = self.model
        # Prescribe 24 K grains, spanning both directions and extremes of heat exchange.
        mass = np.array([1., 1.e-80, 1.e35, 1.])
        g = grains(m, mass[:, None]*np.array([.3, .7]))
        T = np.array([1.e6, 12., 48., 2.])
        C = P24*mass*np.array([1.e-30, 1., 2., 1.e30])
        expected = C*(1. - 24./T)
        R = P24*mass - expected
        heat, ir = jax.jit(equilibrate)(m, g, R, C, T)
        np.testing.assert_allclose(heat, expected, rtol=1.e-12)
        np.testing.assert_allclose(ir, P24*mass, rtol=1.e-12)
        np.testing.assert_allclose((R + heat - ir)/(R + C), 0., atol=2.e-16)
        # Strong collisions alone lock the grains to the gas temperature.
        sparse = grains(m, np.array([1.e-280, 0.]))
        heat, ir = jax.jit(equilibrate)(m, sparse, 0., 1.e40, 24.)
        np.testing.assert_allclose(ir, P24*1.e-280, rtol=1.e-12)
        np.testing.assert_array_equal(ir, heat)
