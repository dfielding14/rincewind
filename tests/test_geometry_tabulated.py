"""Sampled flow tubes on the moving mesh and in saved runs."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator

from rincewind.bubble import bubble, halo_cooling
from rincewind.checkpoint import claim
from rincewind.geometry import Tabulated, describe, from_run, parse_options
from rincewind.inflow import sonic_flow
from rincewind.radial import centers, rate, volumes
from rincewind.refine import read_setup
from rincewind.wind import simulate


class MeasuredTube(unittest.TestCase):
    tube = Tabulated(.4, [0., .2, .6, 1., 2.7], [1., 2., 1., .005, 2.2])

    def test_area_and_derivatives(self):
        g = self.tube
        curve = PchipInterpolator(g.radii, g.areas)
        r = np.linspace(g.R, 2.69, 150)
        h = r*curve(r, 1)/curve(r)
        assert_allclose(g.area(r), curve(r), rtol=1.e-13)
        assert_allclose(g.dlog_area(r), h, rtol=1.e-12)
        assert_allclose(g.d2log_area(r), h*(1-h)+r*r*curve(r, 2)/curve(r), rtol=1.e-11)
        self.assertGreaterEqual(g.area(r).min(), .005)
        assert_allclose(g.area([0., .2, .4, 3.]), [0., .25*curve(.4), curve(.4), 2.2])
        assert_allclose(g.dlog_area([.2, 3.]), [2., 0.])
        # An axial cross section can have A(R)/R² > 4 pi.
        gap = Tabulated(.1, [.2, 1.], [1., 2.])
        assert_allclose(gap.area([.05, .15, .6, 5.]), [.25, 1., 1.5, 2.])
        self.assertAlmostEqual(gap.omega, 100.)

    def test_conical_extension(self):
        g = Tabulated(1., [1., 2., 3.], [1., 8., 6.], cone_start=5.)
        # A repeated last area fixes the slope there without moving the samples.
        curve = PchipInterpolator([1., 2., 3., 5.], [1., 8., 6., 6.])

        def area(r):
            if r < 3.:
                return curve(r)
            t = min((r-3.)/2., 1.)
            return (6./9)*(r*r-6.*(r-3.)*(1.-t)**2)

        r = np.linspace(1., 8., 65)
        assert_allclose(g.area(r), [area(z) for z in r], rtol=1.e-14)
        for z, slope in [(3., 0.), (5., 2.)]:
            sides = [np.nextafter(z, 0.), z, np.nextafter(z, np.inf)]
            assert_allclose(g.area(sides), area(z), rtol=1.e-14)
            assert_allclose(g.dlog_area(sides), slope, atol=1.e-14)
        ref = [quad(lambda z: z**k*area(z), 1., 8., points=g.knots)[0] for k in (0, 1, -1)]
        for xp in (np, jnp):
            assert_allclose(g.moments(1., 8., xp), ref, rtol=1.e-13)

    def test_optional_cone_in_archives(self):
        g = self.tube
        old = dict(geometry_kind="tabulated", geometry_R=g.R,
                   geometry_radii=g.radii, geometry_areas=g.areas)
        self.assertEqual(describe(g), old)
        self.assertEqual(from_run(old), g)
        cone = Tabulated(g.R, g.radii, g.areas, cone_start=4.)
        self.assertEqual(describe(cone), dict(old, geometry_cone_start=4.))
        file = BytesIO()
        np.savez(file, **describe(cone))
        file.seek(0)
        with np.load(file, allow_pickle=False) as saved:
            self.assertEqual(from_run(saved), cone)
        for end in [1., g.radii[-1], np.inf, np.nan]:
            with self.assertRaisesRegex(ValueError, "cone_start"):
                Tabulated(g.R, g.radii, g.areas, cone_start=end)

    def test_moments(self):
        g = self.tube
        a = np.array([0., .32, .4, .65, .99, .3, 2.7])
        b = np.array([.15, .8, 2.7, .91, 1.02, 12., 7.])
        ref = [[quad(lambda r: r**k*g.area(r), x, y, points=g.knots, epsrel=1.e-12, epsabs=1.e-16)[0]
                for x, y in zip(a, b)] for k in (0, 1, -1)]
        assert_allclose(g.moments(a, b), ref, rtol=2.e-13)
        compiled = jax.jit(lambda x, y: g.moments(x, y, jnp))
        assert_allclose(compiled(a, b), ref, rtol=2.e-13)
        # A face can barely move, stand still, or travel inward.
        x = np.array([.3, .6, .85, 1., 3.])
        y = x+np.array([1.e-12, 0., -1.e-11, 1.e-13, 1.e-10])
        assert_allclose(g.mean_area(x, y), g.area((x+y)/2), rtol=1.e-14)
        f = np.array([.2, .95, .4, .012, .38, .76, .9])
        r = np.asarray(g.radius(a, b, f))
        assert_allclose(g.moments(a, r)[0], f*ref[0], rtol=1.e-12)
        # A narrow section must keep its volume even between two large ones.
        throat = Tabulated(1., [1., 2., 3., 4., 5.], [1., 1.e-18, 1.e-18, 1.e-18, 1.])
        assert_allclose(throat.moments(2., 4.), [2.e-18, 6.e-18, 1.e-18*np.log(2.)])

    def test_pressure_force_and_swept_volume(self):
        g = self.tube
        x = jnp.linspace(.1, 3., 32)
        y = x+.07*jnp.sin(3*x)
        v = volumes(x, g)
        swept = (y-x)*g.mean_area(x, y, jnp)
        assert_allclose(jnp.diff(swept), volumes(y, g)-v, atol=2.e-15)
        r = centers(x, g)
        gas = jnp.column_stack((jnp.ones_like(r), 0*r, .7+.3*r, 0*r))
        rhs, _, _ = rate(gas, x, g.area(x, jnp), 0*x, (0., 3.), None, geometry=g)
        assert_allclose(rhs[2:-2, 1], -.3*v[2:-2], rtol=1.e-11)

    def test_wind_and_archive(self):
        g = Tabulated(.04, [0., .045, .075, .12, .25], [.003, .005, .008, .007, .018])
        run = simulate(mdot=.2, pdot=.5, power=1., geometry=g, rout=.2, p0=.05,
                       n=32, end=.005, frames=2, cooling=None, subcycle_enabled=False)
        assert_allclose(run["source"], [.2, .5, 1., .2])
        self.assertIn(g.R, run["edges"][-1])
        self.assertGreater(run["edges"][-1, 16], run["edges"][0, 16])
        assert_allclose(run["residual"], 0., atol=1.e-13)
        file = BytesIO()
        np.savez(file, **run)
        file.seek(0)
        with np.load(file, allow_pickle=False) as saved:
            self.assertEqual(from_run(saved), g)

    def test_table_and_checkpoint(self):
        g = self.tube
        with TemporaryDirectory() as tmp:
            table = Path(tmp)/"area.txt"
            np.savetxt(table, np.column_stack((g.radii, g.areas)))
            with self.assertRaisesRegex(ValueError, "omega"):
                parse_options(dict(area_table=table, omega=1.), g.R)
            unsafe = Path(tmp)/"wind.partial"
            unsafe.write_bytes(table.read_bytes())
            with self.assertRaisesRegex(ValueError, "preserves"):
                parse_options(dict(area_table=unsafe, out=Path(tmp)/"wind"), g.R)
            args = dict(area_table=table)
            parse_options(args, g.R)
            self.assertEqual(args["geometry"], g)
            folder = claim(Path(tmp)/"checkpoint", **describe(g))
            setup, _ = read_setup(folder)
            self.assertEqual(setup["geometry"], g)
            self.assertEqual(hash(setup["geometry"]), hash(g))

    def test_steady_inflow(self):
        r = np.array([1., 2., 4., 8., 16., 32., 64., 120.])
        g = Tabulated(1., r, r**2)
        control = bubble(10., 0., 8., geometry=g, n=32, end=.01, frames=1)
        assert_allclose(control["q"][-1], control["q"][0], rtol=1.e-10, atol=1.e-12)

    def test_invalid_samples_and_sonic_points(self):
        for r, area in [([1.], [1.]), ([0., 1.], [2.]), ([0., .3], [1., 2.]),
                        ([-1., 1.], [1., 2.]), ([1., 1.], [1., 2.]), ([0., np.inf], [1., 2.]),
                        ([0., 1.], [0., 2.]), ([0., 1.], [1., np.nan])]:
            with self.subTest(r=r, area=area), self.assertRaises(ValueError):
                Tabulated(.4, r, area)
        for sonic in self.tube.knots:
            with self.assertRaisesRegex(ValueError, "slope or curvature"):
                sonic_flow(.1, 5., 1., sonic, halo_cooling(-2/3), geometry=self.tube)
