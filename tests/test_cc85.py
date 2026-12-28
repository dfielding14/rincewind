"""A thermal and turbulent wind has the same adiabatic Euler solution."""

import unittest

import numpy as np

from rincewind.cascade import Cascade
from rincewind.cc85 import profile


class SteadyWind(unittest.TestCase):
    def test_mixing_slow_ejecta_sets_a_central_pressure_limit(self):
        for efficiency in (0., .3, 1.):
            model = Cascade(.75, .1, decay=0., ejecta_drag=efficiency)
            q = profile(0., 1., 1., 2., model)
            fraction = 1.-q["pressure"]/q["pressure_total"]
            np.testing.assert_allclose(fraction, model.fraction*5./(5.+3.*efficiency))
        with self.assertRaises(ValueError):
            Cascade(ejecta_drag=1.01)

    def test_mass_power_and_sonic_point_in_cgs(self):
        R, mass, power = 6.e20, 4.e26, 7.e42
        r = R*np.array([.01, .5, 1., 3., 1.e5])
        q = profile(r, R, mass, power, Cascade(fraction=.8, length=.5*R, decay=.5, growth=1/3))
        rho, v, p = q["rho"], q["velocity"], q["pressure_total"]
        rate = 4*np.pi*r*r*rho*v
        share = np.minimum(1., r/R)**3
        np.testing.assert_allclose(rate, share*mass, rtol=1.e-11)
        np.testing.assert_allclose(rate*(.5*v*v+2.5*p/rho), share*power, rtol=1.e-11)
        np.testing.assert_allclose(v[2]**2, 5*p[2]/(3*rho[2]))
        np.testing.assert_allclose(q["pressure"]+rho*q["sigma"]**2, p)
        self.assertTrue(np.all((q["pressure"] > 0.) & (q["pressure"] < p)))

    def test_steady_eddy_equations_on_both_sides_of_the_source(self):
        r = np.array([.2, .8, 1.2, 5.])
        dr = 1.e-4*r
        model = Cascade(fraction=.3, length=.1, decay=.5, growth=1/3)
        q = profile(np.array([r-dr, r, r+dr]), 1., 4*np.pi, 8*np.pi, model)

        def derivative(name):
            return (q[name][2]-q[name][0])/(2.*dr)

        v, rho, k, L = [q[key][1] for key in ("velocity", "rho", "k", "length")]
        u = np.sqrt(2.*k)
        div = derivative("velocity")+2.*v/r
        stirring = np.where(r < 1., 6.*model.fraction/rho, 0.)
        dilution = np.where(r < 1., 3.*k/rho, 0.)
        loss = model.decay*u**3/L
        np.testing.assert_allclose(v*derivative("k")+2.*k*div/3.+dilution+loss, stirring,
                                   rtol=1.e-6, atol=1.e-7)
        np.testing.assert_allclose(v*derivative("length")+stirring*(L-model.length)/k,
                                   L*div/3.+model.growth*u, rtol=1.e-6)

    def test_wind_builds_the_predicted_turbulence_from_rest_injection(self):
        from rincewind.radial import centers
        from rincewind.wind import simulate

        mass, power = 4*np.pi, 8*np.pi
        model = Cascade(fraction=.3, length=.1, growth=1.)

        def initial(r, q):
            flow = profile(r, 1., mass, power)
            return np.column_stack([flow[k] for k in ("rho", "velocity", "pressure")])

        run = simulate(mass, 0., power, fixed=True, cooling=None, rin=.0001,
                       rsrc=1., rout=10., n=256, end=14., frames=1,
                       turbulence=model, perturb=initial)
        r = centers(run["edges"][-1])
        steady = profile(r, 1., mass, power, model)
        k = run["turbulent_energy"][-1]/run["U"][-1, :, 0]
        L = run["turbulent_length"][-1]
        for mask in (r < 1., (r > 1.1) & (r < 9.)):
            self.assertLess(np.mean(abs(k/steady["k"]-1.)[mask]), .025)
            self.assertLess(np.mean(abs(L/steady["length"]-1.)[mask]), .045)
        np.testing.assert_allclose(run["turbulent_residual"], 0., atol=2.e-11)
