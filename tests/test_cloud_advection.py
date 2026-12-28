"""Analytic transport, donor budgets and layer identities for dilute clouds."""

from functools import partial
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose
from scipy.special import erf

from rincewind import radhydro as rh
from rincewind.clouds import Clouds
from rincewind.cold_flow import transport_grid, velocity, wave_limit_grid
from test_cold_tube import HC, M, R, V, clouds, grid

step = jax.jit(partial(transport_grid, linear=True, faces=True))


class CloudAdvection(unittest.TestCase):
    def test_steady_opposing_streams_on_moving_mesh(self):
        g = grid([.6, .97, 1.23, 1.55, 2.1])
        h = grid([.6, 1.01, 1.20, 1.62, 2.1])
        v = np.array([[.35], [-.4]])

        def steady(mesh):
            return clouds(mesh, np.array([[1.], [1.e-90]])*np.diff(mesh.edge)/R, v)

        C = steady(g)
        supply = C*abs(v[..., None])*V/np.diff(g.edge)[:, None]
        src = supply.at[0, 1:].set(0.).at[1, :-1].set(0.)
        dt = .1*R/V
        s = step(C, g, h, dt, src, None, sink=True)
        self.assertTrue(s.ok)
        assert_allclose(s.C, steady(h), rtol=1.e-14)
        assert_allclose(s.outward, dt*src.sum(axis=1)[::-1], rtol=1.e-14)

    def test_crossing_donors_conserve_composition_and_energy(self):
        phi = lambda x: -V**2*R/x
        g = grid([1., 1.2, 1.4, 1.6, 1.85, 2.], phi)
        h = grid([1., 1.19, 1.43, 1.59, 1.83, 2.], phi)
        C = clouds(g, [1., 2., 5., .1, 0.], [-1., .8, -.6, 1., 0.],
                   HC*np.arange(1., 6.))
        dye = np.array([.05, 1., .2, 0., .9])
        C = jnp.column_stack((C, C[:, 0]*dye, C[:, 0]*(1.-dye)))
        dt = .05*R/V
        src = C*V/R
        s = step(C, g, h, dt, src, None, source_phi=g.phi)
        self.assertTrue(s.ok)
        self.assertTrue(np.all(s.C[:, 3:] >= 0.))
        assert_allclose(s.C[:, 6:].sum(1), s.C[:, 0], rtol=2.e-15)
        thermal = s.C[:, 2]-s.C[:, 0]*(.5*velocity(s.C)**2+h.phi)
        assert_allclose(thermal, s.C[:, 5], rtol=5.e-14)
        self.assertGreater(s.merged.sum(), 0.)
        balance = (s.C-C-dt*src).sum(0)+s.outward.sum(0)
        balance = balance.at[1].add(-s.force).at[2].add((s.merged+s.gravity_error).sum())
        assert_allclose(balance/abs(C).sum(0), 0., atol=2.e-15)

    def test_infall_at_origin(self):
        from rincewind.radhydro.gas import grid as sphere

        g = sphere([0., R, 2.*R], R)
        C = clouds(g, [1., 0.], -1.)
        s = step(C, g, g, .1*R/V, 0*C, HC)
        self.assertTrue(s.ok)
        self.assertGreater(s.force, 0.)
        assert_allclose(s.outward, 0.)
        assert_allclose(s.C[:, 0], C[:, 0])
        assert_allclose((s.C[:, 1]-C[:, 1]).sum(), s.force, rtol=2.e-15)

    def test_marginal_courant_step(self):
        g = grid(np.linspace(1., 2., 5))
        C = clouds(g, [0., .01, 1., .5], 1.)
        dt = wave_limit_grid(C, g, g.edge*0., .5, linear=True)
        assert_allclose(dt, R/(8*V))
        slow = step(C, g, g, dt*(1.-1.e-13), 0*C, HC)
        fast = step(C, g, g, dt*(1.+1.e-13), 0*C, HC)
        self.assertTrue(slow.ok & fast.ok)
        assert_allclose(slow.C, fast.C, rtol=2.e-12)
        # The unlimited linear flux here would export more than the donor holds.
        s = step(C, g, g, 1.1*dt, 0*C, HC)
        self.assertTrue(s.ok)
        self.assertTrue(np.all(s.C >= 0.))
        rejected = step(C, g, g, 2.1*dt, 0*C, HC)
        self.assertFalse(rejected.ok)
        self.assertTrue(np.all(rejected.C >= 0.))

        # Both faces sweep material out of the second cell. On the
        # second stage the right face alone crosses 77% of its width.
        h = grid([1., 1.27, 1.4, 1.75, 2.])
        C = clouds(g, [0., .01, 1., .5], 0.)
        s = step(C, g, h, dt, 0*C, HC)
        self.assertTrue(s.ok)
        self.assertTrue(np.all(s.C >= 0.))
        assert_allclose(s.C.sum(0), C.sum(0), rtol=2.e-15)

    def packet(self, n, linear):
        edge = np.geomspace(1., 2., n+1)
        g = grid(edge, lambda x: .5*V**2*x/R)

        def mass(t):
            z = (edge-1.32-t*(1.-.25*t))/.06
            return .5*np.diff([erf(z), np.clip(z, -1., 1.)])

        C = clouds(g, mass(0.), 1.)
        dt = .15*R/(n*V)

        def advance(i, state):
            c, ok, work = state
            s = transport_grid(c, g, g, dt, 0*C, HC, linear=linear)
            return s.C, ok & s.ok, work+abs(s.gravity_error).sum()

        c, ok, work = jax.lax.fori_loop(0, 2*n, advance, (C, True, 0.))
        self.assertTrue(ok)
        f = np.asarray(c[..., 0])/M
        assert_allclose(velocity(c)[f > 0.]/V, .85, rtol=1.e-12)
        tail = f[1, edge[:-1] > 1.32+.3*(1.-.25*.3)+.06].sum()
        return abs(f-mass(.3)).sum(1), tail, work

    def test_accelerating_gaussian_and_front(self):
        coarse, _, _ = self.packet(48, True)
        fine, tail, work = self.packet(96, True)
        old, beyond, old_work = self.packet(96, False)
        self.assertLess(fine[0], .4*coarse[0])
        self.assertTrue(np.all(fine < .35*old))
        self.assertLess(tail, .4*beyond)
        self.assertLess(work, .15*old_work)

    def test_wind_translates_affine_line_mass(self):
        gas = Clouds(0., 0., 1.e26, 1.e12, f_turb=0., c_drag=0.)
        model = rh.Medium(clouds=gas, cloud_advection="linear", layers=2)
        w = rh.Wind(R*np.arange(13.), R, rh.hydrogen(), medium=model, mode="cie",
                    cie_curve=([10., 1.e8], [0., 0.]))
        m = np.arange(1., 13.)*1.e30
        seed = rh.CloudSeed(m/w.inputs.grid.volume, V, 300.)
        s = w.initial(.1, 300., clouds=seed)
        end = w.advance(s, .2*R/V)
        layers = w.phases(end)["mass"][4:-4, 1:]
        assert_allclose(layers, (m[4:-4, None]-.2e30)*model.layers, rtol=2.e-13)
        with self.assertRaisesRegex(ValueError, "dilute"):
            rh.Medium(clouds=gas, cloud_advection="linear", displacement=rh.Displacement(1.e23))
