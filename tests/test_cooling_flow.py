"""Check sloped cooling, the steady inflow and parcel accretion, with and without a wind."""

import unittest

import jax.numpy as jnp
import numpy as np
from scipy.integrate import quad

from rincewind.bubble import bubble
from rincewind.inflow import sonic_flow
from rincewind.physics import GAMMA, Cooling
from rincewind.radial import centers, rate

SLOPE, CUT = -2/3, .5*10**-1.5  # bubble's defaults, with Lambda(T_vir = 1/2) = 1.
CURVE = Cooling.power_law(.5**-SLOPE, SLOPE, CUT)
PARCELS = np.linspace(0., 1., 11)


class CoolingFlow(unittest.TestCase):
    def test_sloped_cooling(self):
        # Compare with the solution of dT/dt = -(gamma-1) rho A T^a for rho = 2, A = 3.
        for a in (SLOPE, .5):
            expected = (.5**(1-a) - (1-a)*(GAMMA-1)*2*3*.02)**(1/(1-a))
            np.testing.assert_allclose(Cooling.power_law(3., a, CUT).cooled(.5, 2., .02), expected, rtol=1.e-12)

        # Across a break in a table the elapsed time is the integral of dT/[(gamma-1) rho Lambda].
        t, rate = [1., 3., 10.], [1., 5., .5]
        T = float(Cooling(t, rate).cooled(8., 2., 2.8))
        self.assertTrue(1. < T < 3.)
        spent = quad(lambda s: np.exp(-np.interp(np.log(s), np.log(t), np.log(rate))), T, 8., points=[3.])[0]
        self.assertAlmostEqual(spent, (GAMMA-1)*2*2.8, places=10)

    def test_steady_inflow(self):
        for sonic in (.1, 1., 4.):
            profile = sonic_flow(.05, 100., 1., sonic, CURVE)[0]
            r = np.geomspace(.06, 90., 200)
            h = 1.e-4*r
            (rho, v, p), lo, hi = profile(r).T, profile(r-h).T, profile(r+h).T
            dv, dp, dT = (hi[1]-lo[1])/(2*h), (hi[2]-lo[2])/(2*h), (hi[2]/hi[0]-lo[2]/lo[0])/(2*h)
            np.testing.assert_allclose(r*(v*dv + dp/rho), -1., atol=1.e-5)
            hot = p/rho > 1.001*CUT  # Colder gas is held at the cutoff.
            heat = v*(v*dv + GAMMA/(GAMMA-1)*dT + 1/r)
            np.testing.assert_allclose(heat[hot], -(rho*CURVE(p/rho))[hot], rtol=1.e-4)
            rho, v, p = profile(np.array([sonic, 100.])).T
            self.assertAlmostEqual(v[0]**2, GAMMA*p[0]/rho[0])
            self.assertAlmostEqual(.5*v[1]**2 + 2.5*p[1]/rho[1], 1.)  # Phi(100) = -1.

    def test_gravity_on_cold_gas(self):
        # Gas at rest gains momentum at the rate of -rho vc^2/r integrated over each shell.
        x = jnp.asarray(np.geomspace(1., 4., 17))
        q = jnp.tile(jnp.array([2., 0., 1.e-3, 0.]), (16, 1))
        rhs = rate(q, x, 4*np.pi*x**2, jnp.zeros(17), (1., 100.), None)[0]
        np.testing.assert_allclose(rhs[:, 1], -2.*2*np.pi*np.diff(x**2), rtol=1.e-10)

    def test_halo_at_rest(self):
        # An isothermal halo in equilibrium must not start to move, even with cells of 0.4 scale heights.
        x, T = jnp.asarray(np.geomspace(1., 4., 17)), .2
        rho = centers(x)**(-1/T)
        q = jnp.column_stack((rho, 0*rho, rho*T, 0*rho))
        rhs = rate(q, x, 4*np.pi*x**2, jnp.zeros(17), (1., 100.), None)[0]
        weight = rho*2*np.pi*jnp.diff(x**2)
        np.testing.assert_allclose((rhs[:, 1]/weight)[1:-1], 0., atol=1.e-12)

    def test_cold_inflow_on_an_uneven_mesh(self):
        # The exact inflow at Mach 13 must carry one mass flux through cells of 0.1 to 0.9 scale heights.
        profile, mdot = sonic_flow(.05, 100., 1., 10., CURVE)
        x = jnp.asarray(1.5*np.exp(np.r_[0., np.cumsum(CUT*np.linspace(.1, .9, 40))]))
        q = jnp.column_stack((profile(np.asarray(centers(x))), jnp.zeros(40)))
        flux = rate(q, x, 4*np.pi*x**2, jnp.zeros(41), (1., 100.), None)[1]
        np.testing.assert_allclose(flux[2:-2, 0], -mdot, rtol=1.e-3)

    def test_control_stays_steady(self):
        run = bubble(1., 0., 1., n=64, end=.5, frames=2, parcel_edges=PARCELS)
        np.testing.assert_allclose(run["q"][-1], run["q"][0], rtol=1.e-10, atol=1.e-12)
        np.testing.assert_allclose(run["ambient_accreted"], run["inflow"]*run["t"], rtol=1.e-10)
        # The first five parcels reach the sink by t = 0.5, in order of their mass labels.
        np.testing.assert_allclose(run["parcel_t_acc"], [.05, .15, .25, .35, .45]+5*[np.nan], atol=1.e-3)

    def test_wind(self):
        run = bubble(1., 10., 10., n=64, end=.1, frames=1, parcel_edges=PARCELS)
        r, q = np.asarray(centers(run["edges"][-1])), run["q"][-1]
        ahead = r > 1.3*run["shock_radius"][-1]
        self.assertGreater(ahead.sum(), 20)
        expected = sonic_flow(.05, 100., 1., 1., CURVE)[0](r)
        np.testing.assert_allclose(q[ahead, :3], expected[ahead], rtol=.003)
        # Wind also reaches the sink. Only ambient gas may advance the parcel labels.
        ambient = (run["U"][:, :, 0]-run["U"][:, :, 3]).sum(axis=1)
        np.testing.assert_allclose(ambient[-1]+run["ambient_accreted"][-1], ambient[0]+.1*run["inflow"], rtol=1.e-10)
