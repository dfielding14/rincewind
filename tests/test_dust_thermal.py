"""Independent stopping and photoelectron energy integrals."""

import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose

from dust_inputs import plasma
from rincewind.dust.model import grains, mixture
from rincewind.dust.optics import Optics
from rincewind.dust.thermal import M_E, _electron_deposition, collisions, photoelectric
from rincewind.radiation.atoms import EV, K_B, M_H


def model(energy=(10.,)):
    net = plasma(np.asarray(energy)*EV)
    opacity = np.tile([[[4.e4], [2.e5]]], (1, 1, len(energy)))
    optics = Optics([1.e-5], opacity, 0.*opacity, 0.*opacity)
    return mixture(net, sizes=[1.e-5], optics=optics)


def stopping(column, T):
    """Direct Maxwellian integral, Dwek (1987) Eqs. 2–5."""
    y = np.geomspace(1.e-5, 50., 2049)
    logE = np.log10(np.maximum(20., T[..., None]*(K_B/EV)*y))
    path = 10.**(-8.15 + .502*logE + .1466*logE**2)
    # Invert the range relation for exiting electrons. Below 20 eV the
    # columns in this test stop every incident electron except reflections.
    remain = np.log10(np.maximum(path - column[..., None], 1.e-8))
    exit_energy = (np.sqrt(.502**2 + 4*.1466*(8.15+remain)) - .502)/(2*.1466)
    fraction = np.minimum(.875, 1. - 10.**(exit_energy-logE))
    return .5*np.log(y[1]/y[0])*np.sum(y**3*np.exp(-y)*fraction, axis=-1)


class DustThermal(unittest.TestCase):
    def test_stopping_integral(self):
        T = np.geomspace(1.e4, 1.e9, 21)[:, None]
        column = np.geomspace(1.e-7, 1.e-3, 13)[None, :]
        h = np.asarray(jax.jit(_electron_deposition)(column, T))
        assert_allclose(h, stopping(column, T), rtol=.023)
        self.assertTrue(np.all((h > 0.) & (h <= .875 + 1.e-15)))
        self.assertTrue(np.all(np.diff(h, axis=1) >= -1.e-15))

    def test_collision_rates_and_limits(self):
        m = model()
        a = 1.e-6
        unit = (4*np.pi/3)*m.density[0]*a**3
        g = grains(m, np.array([unit, 0.]), size=a)
        rate = jax.jit(collisions)
        T = 1.e5
        full = np.pi*a**2*2*K_B*T*np.sqrt(8*K_B*T/(np.pi*M_E))
        assert_allclose(rate(m, g, 1., 0., T), .875*full, rtol=1.e-5)
        # H critical energy equals kT.
        hot = 133.e3*EV*.01/K_B
        expected = full*(hot/T)**1.5*np.sqrt(M_E/M_H)*(1.-1.5/np.e)
        assert_allclose(rate(m, g, 0., 1., hot), expected)
        self.assertEqual(rate(m, g, 1., 1., T, T), 0.)
        self.assertLess(rate(m, g, 1., 1., 10., 30.), 0.)
        self.assertEqual(rate(m, grains(m, 0.), 1., 1., T), 0.)
        self.assertEqual(rate(m._replace(cooling=0.), g, 1., 1., T), 0.)

    def test_transparent_grains_cool_by_mass(self):
        m = model()
        g = grains(m, np.array([1., 0.]), size=np.array([[1.e-6], [1.e-5]]))
        cool, hot = jax.jit(collisions)(m, g, 1., 0., np.array([[1.e5], [1.e9]]))
        # At equal mass the small grains have ten times the area. In the
        # transparent limit the longer paths in large grains compensate.
        assert_allclose(cool[0]/cool[1], 10., rtol=1.e-5)
        assert_allclose(hot[0]/hot[1], 1., rtol=.002)

    def test_current_balance_and_escaping_energy(self):
        E = np.array([7.5, 12.5])
        m = model(E)
        a = 1.e-6  # 100 Å, smaller than the seed radius
        unit = (4*np.pi/3)*m.density[0]*a**3
        g = grains(m, np.array([unit, 0.]), size=a)
        flux = np.array([1.e9, 2.e8])
        absorbed = unit*4.e4*flux*E*EV
        hi = E - 4.4 - (.5+.006)*.144
        x = (hi + .144)/4.4
        enhancement = (11**2 - 2*11 + 2 - 2*np.exp(-11.))/(11**2*(1 - 2/np.e))
        attempts = .009*x**5/(1. + .037*x**5)*enhancement

        # Prescribe eU and infer the required electron density. Integrate
        # the outgoing WD01 parabolas with a two-point Gaussian rule.
        u = np.array([0., 1., 4., 7.2])[:, None, None]
        low = -.144 - u
        high = hi[:, None] - u
        bound = np.maximum(high, 0.)
        e = bound*(.5 + np.array([-1, 1])/np.sqrt(12.))
        weights = .5*bound*6*(e-low)*(high-e)/(high-low)**3
        emitted = (absorbed/(E*EV)*attempts) @ weights.sum(axis=-1).T
        T = 300.
        capture = np.pi*a**2*.5*(1-np.exp(-10.))*np.sqrt(8*K_B*T/(np.pi*M_E))
        ne = emitted/(capture*(1+u.ravel()*EV/(K_B*T)))
        expected = (absorbed/E*attempts) @ (e*weights).sum(axis=-1).T
        got = jax.jit(photoelectric)(m, g, absorbed, flux, ne, T)
        assert_allclose(got, expected, rtol=2.e-6)
        self.assertTrue(np.all(np.diff(got) < 0.))
        self.assertTrue(np.all((got > 0.) & (got < absorbed.sum())))

    def test_only_measured_fuv_absorption_can_heat(self):
        m = model([4., 7.5, 13.6, 100.])
        g = grains(m, np.array([[1., 0.], [0., 1.], [1., 1.], [0., 0.]]))
        rate = jax.jit(photoelectric)
        power = np.array([1.e30, 1., 1.e30, 1.e30])
        heat = rate(m, g, power, power, 1., 1.e4)
        # Only graphite emits at 7.5 eV. Silicate absorbs five times
        # more power per gram and dilutes the mixture's efficiency.
        self.assertGreater(heat[0], 0.)
        assert_allclose(heat, heat[0]*np.array([1., 0., 1./6, 0.]))
        assert_allclose(rate(m._replace(pe=.5), g, power, power, 1., 1.e4), heat*.5)
        assert_allclose(rate(m, g, power, power, 0., 1.e4), 0.)
        assert_allclose(rate(m, g, power*0., power, 1., 1.e4), 0.)
        assert_allclose(rate(model([1., 2., 13.6, 20.]), g, power, power, 1., 1.e4), 0.)
