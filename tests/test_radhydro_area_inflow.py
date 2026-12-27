"""Transonic inflow in cgs. Check the local equations and both boundaries."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.geometry import Flared, Fluted, Tabulated
from rincewind.physics import GAMMA as g
from rincewind.radhydro import cooling_flow, hydrogen, solar_cooling
from rincewind.radiation.atoms import M_H


R, VC = 200.*3.086e18, 130.e5
LOSS = 1.e-22  # erg cm³/s per n_H²
CONSTANT = ([1.e4, 1.e7], [LOSS, LOSS])


def flow(s, model, curve=CONSTANT):
    return cooling_flow(.05*R, 100*R, VC, s*R, hydrogen(), curve, geometry=model)


class TubeInflow(unittest.TestCase):
    def test_cone_normalization(self):
        sphere, total = flow(1., None)
        cone, rate = flow(1., Fluted(R, 1., R, R, omega=np.pi))
        r = R*np.geomspace(.05, 100., 45)
        assert_allclose(rate, total/4, rtol=1.e-9)
        assert_allclose(cone(r), sphere(r), rtol=1.e-8)

    def test_solar_loss_inside_and_outside_source(self):
        tube = Fluted(R, .75, 2.5*R, .2*R, omega=2*np.pi)
        for s in (.1, 10.):
            profile, mdot = flow(s, tube, solar_cooling())
            r = R*np.r_[s, np.geomspace(.05, 100., 51)]
            rho, v, p = profile(r).T
            mach = -v/np.sqrt(g*p/rho)
            assert_allclose(-tube.area(r)*rho*v, mdot, rtol=1.e-14)
            assert_allclose(mach[0], 1., rtol=1.e-14)
            self.assertTrue(np.all(mach[r < s*R] > 1.))
            self.assertTrue(np.all(mach[r > s*R] < 1.))
            assert_allclose(.5*v[-1]**2+g/(g-1)*p[-1]/rho[-1], VC**2, rtol=1.e-10)

    def test_curved_sonic_slope(self):
        tube = Fluted(R, 1.08, 2.5*R, .2*R, omega=2*np.pi)
        profile, mdot = flow(2.25, tube)
        # Recover d ln |v| / d ln r from the local Euler equations on
        # either side of the singularity. Its limit depends on d² ln A.
        eps = 3.e-6
        r = 2.25*R*np.exp([-eps, eps])
        rho, v, p = profile(r).T
        heat = r*tube.area(r)*(rho/M_H)**2*LOSS/mdot
        cs2 = g*p/rho
        slope = (tube.dlog_area(r)*cs2-VC**2-(g-1)*heat)/(v*v-cs2)
        assert_allclose(slope.mean(), np.log(v[1]/v[0])/(2*eps), rtol=1.e-8)

    def test_plateau_opening_into_a_conical_halo(self):
        # The area curvature gives a steep sonic slope. Starting Newton
        # from a spherical velocity profile alone misses this solution.
        z = np.array([1., 3., 6., 10., 12.5, 15., 20., 25., 30., 40., 60., 80., 110.])
        area = z*z
        area[:4] = [5., 35., 93., 12.5**2]
        shape = Tabulated(R, z*R, area*R**2)
        s = 13.45
        profile, mdot = flow(s, shape)
        r = R*np.array([1., s, 100.])
        d, u, p = profile(r).T
        mach = -u/np.sqrt(g*p/d)
        self.assertGreater(mach[0], 1.)
        assert_allclose(mach[1], 1.)
        self.assertLess(mach[2], 1.)
        assert_allclose(-shape.area(r)*d*u, mdot)
        assert_allclose(.5*u[-1]**2+g/(g-1)*p[-1]/d[-1], VC**2, rtol=1.e-10)

    def test_momentum_and_energy_across_area_joins(self):
        table = Tabulated(R, R*np.array([1., 5., 20.]), R**2*np.array([1., 21., 450.]))
        for model in (Flared(R, 4*R), table):
            profile, mdot = flow(.1, model)
            knots = np.asarray(getattr(model, "knots", [R]))
            r = np.r_[.1*R, knots, .9999*knots, 1.0001*knots, 50*R]
            rho, _, _ = profile(r).T
            h = 1.e-5
            lo, hi = profile(r*np.exp([[-h], [h]]))
            kinetic = (hi[:, 1]**2-lo[:, 1]**2)/(4*h)
            pressure = (hi[:, 2]-lo[:, 2])/(2*h*rho)
            enthalpy = g/(g-1)*(hi[:, 2]/hi[:, 0]-lo[:, 2]/lo[:, 0])/(2*h)
            heat = r*model.area(r)*(rho/M_H)**2*LOSS/mdot
            assert_allclose(kinetic+pressure, -VC**2, rtol=2.e-5)
            assert_allclose(kinetic+enthalpy+VC**2, heat, rtol=2.e-5)

    def test_isothermal_core_crosses_source_boundary(self):
        profile, _ = flow(10., Flared(R, 2*R))
        r = R*np.geomspace(.05, 1.2, 25)
        rho, v, p = profile(r).T
        theta = p[0]/rho[0]
        assert_allclose(p/rho, theta, rtol=1.e-12)
        constant = .5*v**2+VC**2*np.log(r/R)+theta*np.log(rho/rho[0])
        assert_allclose(constant, constant[0], rtol=1.e-12)

    def test_invalid_sonic_points_and_floor_balance(self):
        for s, model, error in [
                (1., Flared(R, R), "joins"),
                (2., Flared(R, 10*R), "Bernoulli"),
                (1.5, Fluted(R, .2, 1.5*R, .05*R), "increasing"),
                (10., Fluted(R, .2, 1.5*R, .05*R), "heating"),
                (10., Fluted(R, 2., 1.5*R, .0001*R, omega=np.pi), "available cooling")]:
            with self.assertRaisesRegex(ValueError, error):
                flow(s, model)

    def test_inner_flow_cannot_skip_a_narrow_throat(self):
        # An adaptive step across the flat section can miss this contraction.
        r = R*np.r_[1., 3., 4.2, 4.3999, 4.4, 4.4001, 4.6, 5.2, np.geomspace(6., 100., 21)]
        area = r*r
        area[2:7] = area[4]
        area[4] *= .01
        with self.assertRaisesRegex(ValueError, "Supersonic"):
            flow(10., Tabulated(R, r, area))
