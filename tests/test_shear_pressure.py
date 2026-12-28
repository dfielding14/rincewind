"""Stress, tracer transport and pressure work in a steady radiating layer."""

from pathlib import Path
import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind import shear, shear_pressure


class ShearPressure(unittest.TestCase):
    def test_exact_profile_and_pressure_work(self):
        # Constant volumetric cooling fixes x(Y) = (h-cold)/A exactly.
        p = shear_pressure.layer([0., 1.], [2., 1.], 1., cold=0., hot=.7,
                                 slip=np.sqrt(.6), to_cloud=.1, pressure=1.,
                                 variance=.02, mass_flux=.07, strength=.5,
                                 cooling=lambda h, r: 1.)
        f = p.layer
        y = f.fraction

        def exact(y):
            x = .1*y + .6*y**2
            q = .5*(1.-y)*x
            rho = 1./(1./(2.-x+q)+.4*q)
            return x, q, rho, rho*(.02+.4*q)

        x, q, rho, stress = exact(y)
        assert_allclose([f.enthalpy, p.gas_enthalpy, p.density, p.random_pressure],
                        [x, x-q, rho, stress], atol=1.e-11)
        assert_allclose([f.time, f.light.sum(), f.wind_ratio], [1.3*1.8, .9, 1.])
        assert_allclose(p.covariance*rho, .07*np.sqrt(.6)*(1.-y))
        surface = p.tracer_min.max()
        marker = y+(1.-y)*surface
        slack = p.variance*marker-(.07/rho)**2*(1.-marker)
        assert_allclose(slack.min(), 0., atol=1.e-12)

        # Differentiate the exact random pressure independently.
        work = np.imag(exact(y+1.e-12j)[-1])/1.e-12/rho
        assert_allclose(p.dissipation, (1.-y)*(1.1-1.8*y)-work, atol=1.e-10)
        dq = .05 + .5*y - .9*y**2
        budget = .3 - .05 + .02*np.log(2./1.3) + .4*p.dy@(dq*np.log(rho/2.))
        assert_allclose(p.dy@p.dissipation, budget)

    def test_returning_path_and_both_sides_of_a_density_knot(self):
        p = shear_pressure.layer([0., .1, .3], [1., 1., .5], 1.,
                                 cold=0., hot=.1, slip=np.sqrt(1.8), to_cloud=.9,
                                 pressure=1., variance=.1, mass_flux=.01, strength=.2,
                                 cooling=lambda h, r: 1.)
        y = p.layer.fraction
        assert_allclose(p.layer.maximum, .9**2/3.2)
        knot = (y < .5) & np.isclose(p.gas_enthalpy, .1, atol=1.e-12, rtol=0.)
        self.assertGreater(np.ptp(p.dissipation[knot]), .1)
        # Arriving at the wind from above uses the slope -2.5.
        assert_allclose([y[0], y[-1], p.dissipation[-1]], [0., 1., -.1628])

    def test_distinct_returning_branches(self):
        h = [0., .002, .02, .0794, .08, .096, .104, .3]
        loss = [20., .01, .01, .01, .2425, .2425, .01, .01]
        for i, peak in enumerate([.0868864, .1008443, .2018083]):
            p = shear_pressure.layer(h, 1., loss, cold=0., hot=.02, slip=1.4,
                                     pressure=1., variance=.01, mass_flux=.01,
                                     strength=.2, branch=i)
            assert_allclose(p.gas_enthalpy.max(), peak, rtol=1.e-5)

    def test_solar_cooling(self):
        T, loss = np.loadtxt(Path(shear.__file__).parent/'radhydro'/'solar.txt', unpack=True)
        h = T/T[0]
        rho = 1./(.4*h+.02)
        table = h, rho, rho**2*loss/loss.max()
        gas = dict(cold=2., hot=100., slip=10., to_cloud=.03)
        ordinary, = shear.layers(*table, **gas)
        params = dict(pressure=1., variance=.02, mass_flux=.001)
        a, b, c = [shear_pressure.layer(*table, **gas, **params, strength=g)
                   for g in (0., .1, .55)]
        assert_allclose([a.layer.time, a.layer.wind_time, a.layer.cloud_time],
                        [ordinary.time, ordinary.wind_time, ordinary.cloud_time], rtol=1.e-5)
        self.assertGreater((a.covariance/a.variance).max(), 5.)
        self.assertLess((b.covariance/b.variance).max(), .5)
        self.assertGreater(b.dissipation.min(), 0.)
        self.assertGreater(c.layer.time, 1.2*ordinary.time)
        self.assertLess((c.covariance/c.variance).max(), .5)
        deficit = c.dy@np.maximum(-c.dissipation, 0.)/c.layer.available
        assert_allclose(deficit, .05035, atol=2.e-5)
        r0 = np.interp(c.gas_enthalpy, h, rho)
        assert_allclose(c.density*(1./r0-.02)+c.random_pressure, 1.)
        L = np.interp(c.gas_enthalpy, h, table[2])*(c.density/r0)**2
        assert_allclose(c.layer.volume@L/c.layer.available, .97, atol=1.e-5)

    def test_unsupported_surface(self):
        p = shear_pressure.layer([0., 1.], 1., [1., 2.], cold=0., hot=1., slip=.2,
                                 pressure=1., variance=0., mass_flux=.01, strength=1.,
                                 cooling=lambda e, r: 1.+e*r)
        self.assertGreater(p.variance.max(), 0.)
        self.assertGreater(p.covariance[0], p.variance[0])
        assert_allclose(p.tracer_min[[0, -1]], [1., 0.])
        L = 1.+p.gas_enthalpy*p.density
        assert_allclose(p.layer.light*p.layer.available, L*p.layer.volume)

    def test_tracer_bound_can_peak_inside_the_layer(self):
        p = shear_pressure.layer([0., .25, 1.], [1., .02, .02], 1., cold=0., hot=1.,
                                 slip=0., pressure=1., variance=.01, mass_flux=.01,
                                 strength=0.)
        i = p.tracer_min.argmax()
        assert_allclose([p.layer.fraction[i], p.tracer_min[i], p.tracer_min[0]],
                        [.5, 12./13., 1./101.])
        assert_allclose(p.dy@p.dissipation, .01*np.log(50.), rtol=1.e-5)

    def test_invalid_inputs(self):
        options = dict(cold=0., hot=1., slip=.2, pressure=1., variance=.1,
                       mass_flux=.01, strength=.1)
        for override in (dict(variance=1.), dict(strength=1.01), dict(mass_flux=-1.),
                         dict(branch=1), dict(cooling=lambda h, r: -r)):
            with self.assertRaises(ValueError):
                shear_pressure.layer([0., 1.], 1., 1., **(options | override))
