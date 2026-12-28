"""Saturated conduction on fixed and material cells, in cgs units."""
import tempfile
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind import radhydro as rh
from rincewind.radhydro import electrons
from test_radhydro_wind import RADII, absorber


class ElectronHeat(unittest.TestCase):
    def test_restart_after_delayed_start(self):
        w = rh.Wind(RADII, 1.e18, absorber(), material_face=3,
                    conduction=rh.Spitzer(.02, start=2.e8, left=1, right=5))
        T = np.array([1.e7]*3 + [2.e6]*3)
        state = w.initial(1.e7/T, T, ions=[0., 1.])
        early = w.advance(state, 1.e8)
        assert_array_equal(early.conducted, 0.)
        s = w.advance(early, 5.e8)
        self.assertGreater(s.conducted[3], 0.)
        assert_array_equal(s.conducted[:2], 0.)
        assert_array_equal(s.conducted[5:], 0.)
        self.assertLess(abs(w.residuals(s)["energy"])/s.initial[2], 2.e-13)
        p = w.profile(s)
        self.assertTrue(np.all(abs(p["electron_power"]) <= p["electron_limit"]))
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder)/"state.npz"
            w.save(s, file)
            final = w.advance(s, 1.e9)
            resumed = w.advance(w.resume(file), 1.e9)
        assert_array_equal(resumed.U, final.U)
        assert_array_equal(resumed.conducted, final.conducted)

    def test_conductivity_integral_and_saturation(self):
        g = rh.Wind(RADII, 1.e18, absorber()).inputs.grid
        T = np.array([1.e4, 2.e4, 1.e6, 1.e6, 1.e8, 1.e5])
        ne = np.ones_like(T)
        # The unsaturated static solution in a slab has linear T^(7/2).
        q = -1.84e-5/30./3.5*np.diff(T**3.5)/np.diff(g.center)
        a = g.area[1:-1]
        rate, cap = electrons.links(g, rh.Spitzer(), T, ne)
        assert_allclose(-rate*np.diff(T), a*q/(1.+a*abs(q)/cap))
        assert_allclose(rate[2]/a[2], 1.84e-5/30.*T[2]**2.5/np.diff(g.center)[2])
        ne[0] = 0.
        lower, _ = electrons.links(g, rh.Spitzer(.01), T, ne)
        upper, bound = electrons.links(g, rh.Spitzer(.01, side="max"), T, ne)
        self.assertEqual(lower[0], 0.)
        self.assertGreater(upper[0], 0.)
        assert_allclose(bound[2], .1*cap[2])
        assert_allclose(lower[2], .01*rate[2])

    def test_solve_detects_new_temperature_gradient(self):
        # Middle cell cools. Limit the flux that now enters it from the left.
        T = np.array([4., 4., 2.])
        F, ok = electrons.transfer(T, np.ones(3), jnp.array([10., 2.]),
                                   jnp.array([.05, 100.]), 1.)
        self.assertTrue(ok)
        assert_allclose(F, [0., .05, .82, 0.])

    def test_stiff_moving_grid_no_negative_temperatures(self):
        edges = 1.e18*np.array([0., 1., 1.1, 1.12, 1.121, 1.2, 2.])
        g = rh.Wind(edges, edges[1], absorber()).inputs.grid
        T = np.array([1.e7, 1.e4, 1.e6, 2.e6, 1.e8, 1.e5])
        n = 1.e7/T
        C = 3.*electrons.K_B*n*g.volume
        solve = jax.jit(electrons.diffuse, static_argnames="model")
        for dt in (1.e7, 3.e10, 1.e13):
            F, ok = solve(g, rh.Spitzer(.2), C, T, n, dt)
            new = T-np.diff(F)/C
            self.assertTrue(ok)
            self.assertGreaterEqual(new.min(), T.min())
            self.assertLessEqual(new.max(), T.max())
            assert_allclose(C@new, C@T, rtol=2.e-14)

    def test_conducting_plasma_does_work_on_clouds(self):
        from rincewind.clouds import Clouds
        from rincewind.geometry import Flared

        R = 1.e18
        m = rh.Medium(Clouds(0., 0., 1.e25, 1.e10), displacement=rh.Displacement(1.e22))
        w = rh.Wind([0., R, 2.*R], R, absorber(), medium=m, tube=6,
                    geometry=Flared(R, 3.*R, 1.), conduction=rh.Spitzer(.1))
        s = w.initial([2., 4.], [1.e7, 5.e6], ions=[0., 1.],
                      clouds=rh.CloudSeed(1.e-23, 0., 1.e4))
        apply = jax.jit(electrons.step, static_argnames="opt")
        U, pool, heat, _, ok = apply(w.grid(s), w.inputs.plasma, w.options,
                                      s.U, s.ions, s.medium, 1.e8)
        self.assertTrue(ok)
        hot = U[:, 2]-s.U[:, 2]
        cold = np.sum(pool.cold[..., 2]-s.medium.cold[..., 2], axis=0)
        self.assertGreater(cold[1], 0.)
        assert_allclose(hot+cold, -np.diff(heat), rtol=2.e-11)

    def test_small_perturbations_decay_at_the_classical_rate(self):
        g = rh.Wind(RADII[:3], RADII[1], absorber()).inputs.grid
        T = 1.e6 + np.array([10., -10.])
        n = 1.e3/g.volume*g.volume[0]
        C = 3.*electrons.K_B*n*g.volume
        rate = (1.84e-5/30.)*1.e15*g.area[1]/(g.center[1]-g.center[0])
        tau = C[0]/(2.*rate)
        advance = jax.jit(electrons.diffuse, static_argnames="model")
        errors = []
        for steps in (4, 8):
            u = T.copy()
            for _ in range(steps):
                F, ok = advance(g, rh.Spitzer(), C, u, n, tau/steps)
                self.assertTrue(ok)
                u -= np.diff(F)/C
            errors.append(abs((u[0]-u[1])/20.-np.exp(-1.)))
        assert_allclose(errors[0]/errors[1], 4., rtol=.015)
