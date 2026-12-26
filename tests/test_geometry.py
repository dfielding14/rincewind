"""Quasi-1D tube area, wall forces and conservation on a moving mesh."""

from io import BytesIO
import unittest

import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.optimize import brentq

from rincewind import budgets
from rincewind.advance import hydro_step, timestepper
from rincewind.diagnostics import source_balance
from rincewind.geometry import Flared, Fluted, from_run
from rincewind.physics import GAMMA, Transport, conductance
from rincewind.radial import centers, rate, volumes
from rincewind.wind import initial_state, simulate


class TubeGeometry(unittest.TestCase):
    def test_constant_solid_angle(self):
        x = np.array([.1, .8, 1.4, 3.])
        for fraction in [1., .25]:
            g = Fluted(1., 1., 2., .1, omega=fraction*4*np.pi)
            assert_allclose(volumes(x, geometry=g), fraction*volumes(x), rtol=2.e-14)
            assert_allclose(centers(x, geometry=g), centers(x), rtol=2.e-14)
            assert_allclose(g.area(x), g.omega*x**2, rtol=2.e-14)

    def test_fluted_solid_angle(self):
        r = np.array([.5, 1., 1.1, 1.2, 1.3, 6.])
        z = np.exp((np.maximum(r, 1.)-1.2)/.1)
        for f in (.2, 2.5):
            g = Fluted(1., f, 1.2, .1, omega=2.)
            angle = g.area(r, xp=np)/r**2
            assert_allclose(angle, 2*(1+(f-1)*(z-np.exp(-2))/(1+z)), rtol=1.e-13)
            assert_allclose(angle[[0, 1, -1]], [2., 2., 2*f])
            # The logarithmic area slope can jump at the source edge.
            u = r[r != 1.]
            h = 1.e-6
            slope = np.log(g.area(u*np.exp(h), xp=np)/g.area(u*np.exp(-h), xp=np))/(2*h)
            assert_allclose(g.dlog_area(u, xp=np), slope, rtol=1.e-8, atol=1.e-9)
            curvature = (g.dlog_area(u*np.exp(h))-g.dlog_area(u*np.exp(-h)))/(2*h)
            assert_allclose(g.d2log_area(u), curvature, rtol=1.e-8, atol=1.e-8)
            if f < 1.:
                self.assertLess(slope[2], 0.)
            else:
                self.assertGreater(slope[2], 2.)

    def test_flared_moments_across_source(self):
        g = Flared(1., 2., omega=2.5)
        x = np.array([.1, .8, 1.4, 3.])
        # Integrate A and r*A analytically, splitting the middle cell at R.
        a, b = np.minimum(x, 1.), np.maximum(x, 1.)
        v = np.diff(2.5*a**3/3 + .5*(4*b + b**3/3))
        m = np.diff(2.5*a**4/4 + .5*(2*b**2 + b**4/4))
        assert_allclose(volumes(x, geometry=g), v, rtol=2.e-14)
        assert_allclose(centers(x, geometry=g), m/v, rtol=2.e-14)
        assert_allclose(g.dlog_area(x, xp=np), np.where(x < 1., 2., 2*x*x/(4+x*x)))

    def test_fluted_moments(self):
        g = Fluted(1., .2, 2., .075, omega=2.)
        x = np.array([.2, .8, 1.95, 2.05, 3.])

        def moment(k):
            return np.array([quad(lambda r: r**k*g.area(r, xp=np), a, b,
                                  points=[1., 2.], epsabs=1.e-13, epsrel=1.e-13)[0]
                             for a, b in zip(x[:-1], x[1:])])

        v = moment(0)
        assert_allclose(volumes(x, geometry=g), v, rtol=2.e-11)
        assert_allclose(centers(x, geometry=g), moment(1)/v, rtol=2.e-11)
        assert_allclose(g.moments(x[:-1], x[1:])[2], moment(-1), rtol=2.e-11)
        # Thin cells and nearly stationary faces need accurate small differences.
        b = x+1.e-11
        assert_allclose(g.mean_area(x, b), g.area(.5*(x+b)), rtol=2.e-14)

    def test_parcel_volume_fraction(self):
        x = np.array([.7, 1.1, 1.6, 2.4, 2.5])
        a, b = x[:-1], x[1:]
        f = np.array([.9, .25, .7, .4])
        for g in (Fluted(1., .15, 2., .05), Flared(1., 2.)):
            r = np.asarray(g.radius(jnp.asarray(a), jnp.asarray(b), jnp.asarray(f)))
            assert_allclose(g.moments(a, r)[0]/g.moments(a, b)[0], f, rtol=2.e-13)

    def test_swept_volume_and_static_gas(self):
        g = Fluted(1., .2, 2., .075, omega=2.)
        x = jnp.linspace(.505, 2.505, 33)
        # One face crosses R. The mesh contracts in some cells and expands in others.
        xn = x - .01*jnp.sin(3*jnp.pi*(x-x[0])/2)
        v, vn = volumes(x, geometry=g), volumes(xn, geometry=g)
        sweep = g.mean_area(x, xn, xp=jnp)*(xn-x)
        assert_allclose(jnp.diff(sweep), vn-v, atol=2.e-13)
        density = jnp.array([2., 0., 3./(GAMMA-1), .8])
        U = v[:, None]*density
        new, flux, _, ok, _ = hydro_step(U, x, xn, .007, (0., 3.), None, 0., geometry=g)
        self.assertTrue(ok)
        assert_allclose(new, vn[:, None]*density, atol=2.e-13, rtol=1.e-12)
        assert_allclose(flux[:, 0], -2*sweep, atol=2.e-13)

    def test_subcycling_preserves_stationary_gas(self):
        # Force a local step without a dynamically important source.
        x = jnp.linspace(.5, 2.5, 65)
        g = Flared(float(x[4]), 1., omega=2.)
        gravity = (0., 2.5)
        q = jnp.tile(jnp.array([1., 0., 1.]), (64, 1))
        state, src = initial_state(x, q, gravity, g.R, 1.e-20, 0., 1.e-20, geometry=g)
        state = state._replace(caps=state.caps.at[31].set(2.e-4))

        def motion(t, x, q):
            w = jnp.where((x > g.R) & (x < x[-1]), jnp.sin(5*x), 0.)
            return w, jnp.inf, lambda dt: x+dt*w

        step = timestepper(motion, src, 1., gravity, None, None, None, .35, 1., 18, geometry=g)
        new, _, _ = step(state, .002, None, 0)
        self.assertGreater(new.substeps, 1)
        density = jnp.array([1., 0., 1./(GAMMA-1), 0.])
        assert_allclose(new.U, volumes(new.x, g)[:, None]*density, rtol=1.e-12, atol=1.e-13)

    def test_linear_pressure_force(self):
        g = Fluted(1., .2, 2., .075, omega=2.)
        x = jnp.linspace(.505, 2.505, 33)
        r = centers(x, geometry=g)
        q = jnp.column_stack((jnp.ones_like(r), 0*r, .7+.3*r, 0*r))
        rhs, _, _ = rate(q, x, g.area(x, xp=jnp), 0*x, (0., 3.), None, geometry=g)
        # The pressure flux and wall force must leave exactly -V dP/dr.
        # Omit the faces touching the piecewise constant boundary cells.
        assert_allclose(rhs[2:-2, 1], -.3*volumes(x, geometry=g)[2:-2], rtol=1.e-11)

    def test_gravity_in_contraction(self):
        g = Fluted(1., .2, 2., .075, omega=2.)
        x = jnp.linspace(1.95, 2.05, 33)
        a = g.area(x, xp=jnp)
        q = jnp.tile(jnp.array([1., 2., .1, 0.]), (32, 1))
        _, _, force = rate(q, x, a, 0*x, (.5, 3.), None, geometry=g)
        gravity = force-.1*jnp.diff(a)
        # A narrowing tube still feels inward gravity.
        integral = g.moments(np.asarray(x[:-1]), np.asarray(x[1:]))[2]
        assert_allclose(gravity, -.25*integral, rtol=1.e-12)

    def test_supersonic_nozzle(self):
        g = Fluted(1., .2, 2., .075, omega=2.)
        x = jnp.linspace(1.95, 2.05, 33)
        a = g.area(x, xp=jnp)
        self.assertTrue(np.all(np.diff(a) < 0.))
        # Isentropic area-Mach relation with sonic density and sound speed both 1.
        astar = .8*float(a[-1])

        def area_ratio(m):
            return (2/(GAMMA+1)*(1+(GAMMA-1)*m*m/2))**((GAMMA+1)/(2*(GAMMA-1)))/m

        ratio = g.area(np.asarray(centers(x, geometry=g)), xp=np)/astar
        mach = np.array([brentq(lambda m: area_ratio(m)-s, 1., 5.) for s in ratio])
        c2 = (GAMMA+1)/(2+(GAMMA-1)*mach**2)
        rho = c2**(1/(GAMMA-1))
        q = jnp.column_stack((rho, mach*np.sqrt(c2), rho*c2/GAMMA, 0*rho))
        rhs, flux, force = rate(q, x, a, 0*x, (0., 3.), None, geometry=g)
        assert_allclose(flux[2:-2, 0], astar, rtol=5.e-4)
        assert_allclose(flux[2:-2, 2], astar*(.5+1/(GAMMA-1)), rtol=5.e-4)
        self.assertLess(np.sum(abs(rhs[2:-2, 1])), .02*np.sum(abs(force[2:-2])))

    def test_conduction_uses_tube_area(self):
        g = Flared(1., 2., omega=2.)
        x = jnp.linspace(.5, 2.5, 33)
        r = centers(x, geometry=g)
        args = r, jnp.ones_like(r), 0*r, x, r, Transport(.1, spitzer=.5, saturation=.1)
        ratio = g.area(x[1:-1], xp=jnp)/(4*jnp.pi*x[1:-1]**2)
        # Hold the distances fixed and check both conductive channels and the cap.
        for tube, sphere in zip(conductance(*args, geometry=g), conductance(*args)):
            assert_allclose(tube, ratio*sphere, rtol=1.e-13)

    def test_wind_budgets_and_archive(self):
        g = Fluted(.04, 2., .045, .005, omega=2.)
        run = simulate(mdot=.2, pdot=.5, power=1., p0=.05, geometry=g, rout=.2,
                       cooling=None, conductivity=1.e-6, moving_budgets=True,
                       n=32, frames=2, end=.005, subcycle_enabled=False)
        assert_allclose(run["U"][0, :, 0], volumes(run["edges"][0], geometry=g))
        assert_allclose(run["source"], [.2, .5, 1., .2])
        self.assertGreater(run["edges"][-1, 16], run["edges"][0, 16])
        self.assertGreater(run["moving_faces"][-1, 4], run["moving_faces"][-1, 0])
        self.assertGreater(abs(run["moving_ale"][-1, :, 7]).max(), 0.)
        assert_allclose(run["residual"], 0., atol=1.e-12)
        assert_allclose(source_balance(run)[0], 0., atol=1.e-12)
        self.assertLess(max(budgets.check_budgets(run).values()), 1.e-9)
        file = BytesIO()
        np.savez(file, **run)
        file.seek(0)
        with np.load(file, allow_pickle=False) as archive:
            self.assertEqual(from_run(archive), g)
        self.assertIsNone(from_run({}))  # Spherical archives predate the geometry metadata.

    def test_invalid_geometry(self):
        for args in [(0., .2, 2., .1), (1., 0., 2., .1), (1., .2, .9, .1),
                     (1., .2, 2., 0.), (1., .2, 2., np.inf), (1., np.nan, 2., .1),
                     (1., 2., 2., .1), (1., .2, 2., .1, 0.)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                Fluted(*args)
        for scale in [0., -1., np.inf, np.nan]:
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                Flared(1., scale)
        with self.assertRaises(ValueError):
            simulate(geometry=Flared(.1, .5), rsrc=.04, n=16, frames=1, end=1.e-6)
