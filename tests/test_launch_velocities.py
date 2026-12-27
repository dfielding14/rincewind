"""Class launch speeds, transport limits and kinetic power."""

from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace
import unittest

import jax.numpy as jnp
import numpy as np

from rincewind.clouds import Clouds, Sizes
from rincewind.cold_flow import injection, launch_limits, velocity, wave_limit_grid
from rincewind.multiphase import CP, source
from rincewind.radial import volumes
from rincewind.wind import simulate


class LaunchVelocities(unittest.TestCase):
    def test_validation_and_resolved_archive(self):
        base = Sizes([1., 2.], [.3, .7])
        for invalid in ([1.], [-1., 0.], [0., np.nan], [[1., 2.]]):
            with self.assertRaisesRegex(ValueError, "velocity"):
                replace(base, velocities=invalid)
        sizes = replace(base, velocities=[0., 3.]).resolve_velocity([-1., 3.])
        np.testing.assert_array_equal(sizes.weights, [0., .3, 0., 0., 0., .7])
        model = Clouds(1., 7., sizes, .1, population="sectional")
        np.testing.assert_array_equal([c.velocity for c in model.classes()], sizes.velocities)
        with self.assertRaisesRegex(ValueError, "launch velocity"):
            replace(model, mass=replace(sizes, velocities=[0.]*6))
        archive = BytesIO()
        np.savez(archive, **{"cloud_"+k: v for k, v in model.metadata(checkpoint=True).items()})
        archive.seek(0)
        with np.load(archive, allow_pickle=False) as run:
            self.assertEqual(Clouds.from_run(run), model)

    def test_cgs_source_and_active_launch_limits(self):
        R, v = 1.e20, 1.e7  # cm, cm/s
        x = R*np.array([.98, 1., 1.1, 1.25, 1.5, 2.])
        g = SimpleNamespace(edge=x, volume=volumes(x), area=4*np.pi*x**2,
                            phi=np.zeros(len(x)-1), face_phi=np.zeros(len(x)))
        sizes = Sizes([1.e35]*3, [.25, .75, 0.], [(1., 1.2), (1.2, 1.4), (1., 1.4)],
                      velocities=[v, 3*v, 100*v])
        m = Clouds(1.e25, 20*v, sizes, 1.e12, launch_outer=1.4)
        src = injection(m, g, R)
        np.testing.assert_allclose(src, source(x, (0., R), R, m))
        expected = m.mdot*np.array([1., 2.5*v, CP*m.temperature+3.5*v**2, 0., 1.e-35])
        np.testing.assert_allclose(src.sum((0, 1)), expected)
        w = np.full_like(x, -.5*v)
        dt = launch_limits(m, x, w, R, .3)
        np.testing.assert_array_equal(np.isinf(dt), [True, False, False, False, True])
        # Only cells 2 and 3 overlap the fast, active class.
        speed = np.array([1.5, 3.5, 3.5])*v
        np.testing.assert_allclose(dt[1:4], .3*np.diff(x)[1:4]/speed)
        expected = (.3*g.volume[1:4]/g.area[2:5]/speed).min()
        np.testing.assert_allclose(wave_limit_grid(src, g, w, .3), expected)
        common = replace(m, mass=replace(sizes, velocities=None))
        explicit = replace(m, mass=replace(sizes, velocities=[m.velocity]*3))
        np.testing.assert_array_equal(injection(common, g, R), injection(explicit, g, R))
        self.assertNotIn("velocities", common.metadata())

    def test_two_speeds_at_one_mass_keep_variance(self):
        sizes = Sizes([1.e-6]*2, [.5, .5], velocities=[.2, .6], velocity_edges=[.4])
        m = Clouds(.002, .4, sizes, .0025, population="sectional", f_mix=0., f_cool=0., c_drag=0.)
        run = simulate(rho0=.01, n=32, end=.002, frames=1, clouds=m)
        self.assertEqual(Clouds.from_run(run), m)
        mass = m.mdot*run["t"][-1]
        injected = run["cold_injected"][-1]
        np.testing.assert_allclose(injected[:3], mass*np.array([1., .4, CP*m.temperature+.1]))
        c = run["cold_classes"][-1]
        speed = velocity(c)
        for stream, v, actual in zip(c, sizes.velocities, speed):
            np.testing.assert_allclose(actual[stream[:, 0] > 0.], v)
        # A mass-weighted line profile contains the full spread of stream speeds.
        variance = (c[..., 0]*(speed-.4)**2).sum()/c[..., 0].sum()
        np.testing.assert_allclose(variance, .04)
        self.assertTrue(jnp.any(jnp.all(c[..., 0] > 0., axis=0)))
        for key in ("hot_residual", "cold_residual", "residual"):
            np.testing.assert_allclose(run[key], 0., atol=1.e-11)
