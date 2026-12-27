"""Pressureless transport and enthalpy accounting in a contracting cgs tube."""

from collections import namedtuple
from dataclasses import replace
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from rincewind.clouds import Clouds, Sizes
from rincewind.cold_flow import injection, transport_grid, transport_step, velocity, wave_limit_grid


R, V, M, HC = 1.e20, 1.e7, 1.e35, 1.e12  # cm, cm/s, g, erg/g
Grid = namedtuple("Grid", "edge center area volume phi face_phi")
STEP = jax.jit(transport_grid)


class Cone:
    """Contracts toward an apex at 3R."""

    def area(self, x, xp=np):
        return (3*R-x)**2

    def mean_area(self, a, b, xp=np):
        u, v = 3*R-a, 3*R-b
        return (u*u+u*v+v*v)/3

    def moments(self, a, b, xp=np):
        u, v = 3*R-a, 3*R-b
        vol = (b-a)*self.mean_area(a, b)
        return vol, 3*R*vol-.25*(b-a)*(u+v)*(u*u+v*v), None


TUBE = Cone()


def grid(edges, phi=np.zeros_like):
    x = R*np.asarray(edges)
    vol, first, _ = TUBE.moments(x[:-1], x[1:])
    r = first/vol
    return Grid(x, r, TUBE.area(x), vol, phi(r), phi(x))


def clouds(g, mass, speed, hc=HC):
    m = M*np.asarray(mass)
    v = V*np.asarray(speed)
    return jnp.stack((m, m*v, m*(.5*v**2+hc+g.phi), .1*m, m/M, m*hc), -1)


class ColdTube(unittest.TestCase):
    def test_partial_launch_per_class(self):
        g = grid([.5, 1.2, 1.35, 1.65, 2.], lambda x: V**2*x/R)
        sizes = Sizes([M, M/2], [.3, .7], [(1., 1.3), (1.3, 1.6)])
        model = Clouds(M*V/R, V, sizes, HC/2.5, launch_outer=1.6)
        src = jax.jit(lambda g: injection(model, g, R, geometry=TUBE))(g)
        for c, rates in zip(model.classes(), src):
            vol = -np.diff((3-np.clip(g.edge/R, c.launch_inner, c.launch_outer))**3)
            m = c.mdot*vol/vol.sum()
            expected = np.column_stack((m, m*V, m*(.5*V**2+HC+g.phi), 0*m, m/c.mass))
            np.testing.assert_allclose(rates, expected, rtol=2.e-14)
        np.testing.assert_array_equal(injection(replace(model, mdot=0.), g, 4*R), 0.)
        # The spherical default keeps a class axis even for scalar launch mass.
        src = injection(replace(model, mass=M), g, R)
        vol = np.diff(np.clip(g.edge/R, 1., 1.6)**3)
        np.testing.assert_allclose(src[:, :, 0], [model.mdot*vol/vol.sum()])

    def test_uniform_stationary_material_on_moving_grid(self):
        g = grid([1., 1.3, 1.5, 1.75, 2.])
        h = grid([1., 1.33, 1.48, np.nextafter(1.75, 2.), 2.])
        C = clouds(g, g.volume/R**3, 0.)
        for area in [TUBE.mean_area(g.edge, h.edge), None]:
            s = STEP(C, g, h, R/V, C*0, HC, area=area)
            self.assertTrue(s.ok)
            np.testing.assert_allclose(s.C, clouds(h, h.volume/R**3, 0.), rtol=3.e-15)
        s = transport_step(C, g.edge, h.edge, R/V, C*0, (0., R), HC, False, geometry=TUBE)
        np.testing.assert_allclose(s.C, clouds(h, h.volume/R**3, 0.), rtol=3.e-15)

    def test_moving_sink_needs_explicit_sweep(self):
        g, h = grid([1., 1.3, 1.6, 2.]), grid([1.05, 1.3, 1.6, 2.])
        C = clouds(g, g.volume/R**3, 0.)
        area = TUBE.mean_area(g.edge, h.edge)
        args = C, g, h, R/V, 0*C, None
        self.assertFalse(STEP(*args, sink=True).ok)
        self.assertFalse(STEP(*args, area=area).ok)
        s = STEP(*args, sink=True, area=area)
        self.assertTrue(s.ok)
        np.testing.assert_allclose(s.C, clouds(h, h.volume/R**3, 0.), rtol=3.e-15)
        np.testing.assert_allclose(s.outward, C[0]*(1.-h.volume[0]/g.volume[0]), rtol=3.e-15)

    def test_variable_enthalpy_and_donor_budgets(self):
        phi = lambda x: -.5*V**2*(x/R)**2
        g, h = grid([1., 1.3, 1.6, 2.], phi), grid([1., 1.33, 1.58, 2.], phi)
        mid = grid(.5*(g.edge+h.edge)/R, phi)
        C = clouds(g, [[1., 3., 0.], [4., 1., 2.]], [[-1., .4, 0.], [1., -.6, 1.]],
                   HC*np.array([[1., 3., 1.], [5., 8., 10.]]))
        src = clouds(mid, [[1., 2., 0.], [2., 0., 1.]], .2, 2*HC)*V/R
        dt = .05*R/V
        for sink in (False, True):
            s = STEP(C, g, h, dt, src, None, sink, source_phi=mid.phi)
            self.assertTrue(s.ok)
            self.assertGreater(s.outward[0], 0.)
            self.assertGreater(s.merged.sum(), 0.)
            # Column 5 is an independently advected copy of the initial enthalpy.
            thermal = s.C[..., 2]-s.C[..., 0]*(.5*velocity(s.C)**2+h.phi)
            np.testing.assert_allclose(thermal, s.C[..., 5], rtol=5.e-14)
            balance = (s.C-C-dt*src).sum((0, 1))+s.outward
            expected = np.array([0., s.force, -(s.merged+s.gravity_error).sum(), 0., 0., 0.])
            scale = (abs(C)+abs(dt*src)).sum((0, 1))
            np.testing.assert_allclose((balance-expected)/scale, 0., atol=1.e-15)

    def test_signed_gravity_and_larger_face_limit(self):
        g = grid([1., 1.3, 1.31, 2.], lambda x: -V**2*x/R)
        C = clouds(g, [[1., 0., 0.]], 0.)
        dt = wave_limit_grid(C, g, np.zeros_like(g.edge), .3)
        np.testing.assert_allclose(.5*(V**2/R)*dt**2, .3*g.volume[0]/g.area[0])
        # The narrow empty cell receives material and violates the second stage limit.
        self.assertFalse(STEP(C, g, g, dt, 0*C, HC).ok)

    def packet_error(self, n):
        """Gaussian mass per unit length under constant acceleration."""
        g = grid(np.linspace(1., 2., n+1), lambda x: .5*V**2*x/R)
        x = .5*(g.edge[1:]+g.edge[:-1])/R
        profile = lambda t: np.exp(-.5*((x-1.3-t+.25*t*t)/.06)**2)
        C = clouds(g, profile(0.)/n, 1.)
        dt = .2*R/(V*n)

        def step(i, state):
            c, error, ok = state
            s = transport_grid(c, g, g, dt, 0*C, HC)
            return s.C, error + abs(s.gravity_error).sum(), ok & s.ok

        c, work, ok = jax.lax.fori_loop(0, n, step, (C, 0., True))
        self.assertTrue(ok)
        np.testing.assert_allclose(velocity(c)/V, .9, rtol=2.e-13)
        exact = M*profile(.2)/n
        return np.array([abs(c[:, 0]-exact).sum(), work/V**2])/exact.sum()

    def test_ballistic_packet_converges(self):
        coarse, fine = self.packet_error(64), self.packet_error(128)
        self.assertTrue(np.all(fine < .65*coarse), (coarse, fine))
