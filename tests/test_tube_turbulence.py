"""Scalar advection, heat transfer and shell tracking in non-spherical winds."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose

from rincewind.advance import hydro_step
from rincewind.bubble import bubble
from rincewind.budgets import check_budgets
from rincewind.geometry import Flared, Fluted, from_run
from rincewind.mesh import shell_thickness
from rincewind.physics import GAMMA
from rincewind.radial import centers, volumes
from rincewind.refine import refine
from rincewind.turbulence import Turbulence, links, mix


class TubeTurbulence(unittest.TestCase):
    def test_scalar_flux_uses_swept_volume(self):
        tube = Fluted(1., .2, 2., .075, omega=2.)
        x = np.linspace(.505, 2.505, 33)
        xn = x - .01*np.sin(3*np.pi*(x-x[0])/2)
        model = Turbulence(length_growth=.3)
        # Uniform gas at rest. Only the mesh transports X and L.
        density = np.array([1., 0., 3./(GAMMA-1), .4, .03, .02])
        U = volumes(x, tube)[:, None]*density

        @jax.jit
        def advance(U):
            return hydro_step(U, x, xn, .007, (0., 3.), None, 0., geometry=tube, turbulence=model)

        final, flux, _, ok, _ = advance(U)
        self.assertTrue(ok)
        assert_allclose(final, volumes(xn, tube)[:, None]*density, atol=2.e-13, rtol=1.e-12)
        swept = tube.mean_area(x, xn)*(xn-x)
        assert_allclose(flux[:, 4:], -swept[:, None]*density[4:], atol=1.e-15)

    def test_heat_and_variance_scale_with_face_area(self):
        tube = Flared(1., 2., omega=2.)
        x = np.geomspace(1., 4., 25)
        r = centers(x, tube)
        T = np.where(r < 2., 8., .125)
        rho, X = 1/T, np.where(r < 2., .08, .004)
        mass = rho*volumes(x, tube)
        model = Turbulence(seed=0., growth=0., decay=0.)
        # Fix centroid distances to isolate the area in each link and cap.
        args = T, rho, X, x, r, np.ones_like(T, dtype=bool), model
        ratio = tube.area(x[1:-1])/(4*np.pi*x[1:-1]**2)
        for actual, spherical in zip(links(*args, geometry=tube), links(*args)):
            assert_allclose(actual, ratio*spherical, rtol=2.e-14)

        step = jax.jit(mix, static_argnames=("model", "geometry"))
        temp, scalar, heat = step(T, rho, 0*r, X, mass, x, r, .1, model, geometry=tube)
        self.assertGreater(heat[12], 0.)
        self.assertGreater(scalar[12], X[12])
        assert_allclose(mass*(temp-T)/(GAMMA-1), -np.diff(heat), atol=1.e-13)
        assert_allclose(mass @ scalar, mass @ X, rtol=2.e-14)

    def test_shell_width_from_mass_and_local_area(self):
        tube = Flared(1., 2., omega=2.)
        x = np.array([.9, 1., 2., 3., 4.])
        rho = np.array([1., 2., 5., 1.])
        width = shell_thickness(x, rho, rho > 1., 2., pressure=1., cut=.01, geometry=tube)
        # Outside the source A is proportional to 4+r². The constant
        # cancels between the selected mass and the cold mass per length.
        mass = rho[1:3] @ np.diff(4*x[1:4] + x[1:4]**3/3)
        assert_allclose(width, mass/(8.*100.), rtol=2.e-14)

    def test_refine_wind_with_active_mixing(self):
        tube = Flared(1., .4, omega=2.)
        model = Turbulence(initial_mach=.02, length_growth=.3, entrainment=.4)
        with TemporaryDirectory() as tmp:
            parent = Path(tmp)/"parent"
            coarse = bubble(2., 30., 8., fp=.5, n=64, frames=8, end=.8, checkpoint=parent,
                            geometry=tube, turbulence=model, shell_cells=8, moving_budgets=True)
            fine = refine(parent/"00008.npz", n=128, frames=1, end=.82, checkpoint=Path(tmp)/"child")

        self.assertGreater(coarse["moving_ale"][-1, -1, 7], 0.)
        self.assertGreater(coarse["turbulent_power"].max(), 0.)
        self.assertEqual(from_run(fine), tube)
        self.assertEqual(fine["shell_cells"], 16)
        np.testing.assert_array_equal(fine["moving_faces"][0], 2*coarse["moving_faces"][-1])
        np.testing.assert_array_equal(fine["moving_ale"][0], coarse["moving_ale"][-1])
        assert_allclose(fine["U"][0].reshape(64, 2, 4).sum(1), coarse["U"][-1], rtol=2.e-12)
        for field in ("turbulent_mach2", "turbulent_length_state"):
            before = coarse["U"][-1, :, 0]*coarse[field][-1]
            after = fine["U"][0, :, 0]*fine[field][0]
            assert_allclose(after.reshape(64, 2).sum(1), before, rtol=2.e-14)

        for run in (coarse, fine):
            self.assertLessEqual(run["thermal_peak"].max(), run["thermal_limit"])
            assert_allclose(run["residual"], 0., atol=2.e-10)
            self.assertLess(max(check_budgets(run).values()), 1.e-10)
            # Recompute the archived cap from pressure and both transport speeds.
            q, X = run["q"], run["turbulent_mach2"]
            p, T = q[..., 2], q[..., 2]/q[..., 0]
            speed = np.sqrt(GAMMA*np.minimum(T[:, 1:], T[:, :-1])*.5*(X[:, 1:]+X[:, :-1]))
            entrain = GAMMA/(GAMMA-1)*run["turbulent_entrainment_speed"][:, 1:-1]
            area = tube.area(run["edges"][:, 1:-1])
            cap = area*np.minimum(p[:, 1:], p[:, :-1])*np.maximum(speed, entrain)
            cap[run["turbulent_blocked"][:, 1:-1]] = 0.
            assert_allclose(run["turbulent_heat_cap"][:, 1:-1], cap, rtol=2.e-13)
