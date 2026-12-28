"""A second internal energy reservoir in the dimensionless wind."""

import unittest

import numpy as np

from rincewind.cascade import Cascade
from rincewind.geometry import Flared
from rincewind.wind import simulate


class StirredWind(unittest.TestCase):
    def test_same_euler_flow_but_different_temperature(self):
        setup = dict(mdot=4., pdot=2., power=8., cooling=None, p0=.1, rho0=.5,
                     rin=.01, rsrc=1., rout=5., fixed=True, n=32, end=.8, frames=2,
                     subcycle_enabled=False, geometry=Flared(1., 2.))
        thermal = simulate(**setup)
        run = simulate(**setup, turbulence=Cascade(fraction=.2, length=.3, decay=0.))
        np.testing.assert_allclose(run["U"], thermal["U"], atol=2.e-13)
        np.testing.assert_allclose(run["q"][..., 2]+run["turbulent_pressure"], thermal["q"][..., 2])
        np.testing.assert_allclose(run["turbulent_injected"], .2*7.5*run["t"])
        np.testing.assert_allclose(run["turbulent_pressure"], run["q"][..., 0]*run["sigma"]**2)
        self.assertGreater(run["turbulent_energy"][-1].sum(), .1)
        self.assertTrue(np.all(run["q"][..., 2] > 0.))

    def test_cooling_and_decay_on_a_moving_grid(self):
        run = simulate(turbulence=Cascade(fraction=.15, length=.01, mixing=.1),
                       pdot=0., n=32, end=.015, frames=3, moving_budgets=True)
        self.assertGreater(run["turbulent_dissipated"][-1], 0.)
        self.assertGreater(run["radiated"][-1], 0.)
        self.assertTrue(np.any(run["edges"][0] != run["edges"][-1]))
        total = run["turbulent_energy"].sum(axis=1)
        np.testing.assert_allclose(total + run["turbulent_outward"] + run["turbulent_dissipated"]
                                   + run["turbulent_limited"],
                                   run["turbulent_injected"] + run["turbulent_work"], rtol=2.e-12)
        np.testing.assert_allclose(run["residual"][:, 2], 0., atol=2.e-12)

    def test_cloud_wakes_can_supply_all_the_turbulence(self):
        from rincewind.budgets import check_budgets, region_budget
        from rincewind.clouds import Clouds
        from rincewind.feedback import Wake

        clouds = Clouds(.002, .3, 1.e-7, .0025, launch_inner=.9)
        run = simulate(turbulence=Cascade(mixing=.1), wake=Wake(), clouds=clouds,
                       geometry=Flared(.04, .1), rho0=.01, n=32, end=.01, frames=2,
                       moving_budgets=True, confinement=True)
        expected = (run["cold_U"][..., 0]/run["U"][..., 0]
                    * clouds.temperature*run["q"][..., 0]/run["pressure_total"])
        np.testing.assert_allclose(run["cloud_filling"], expected)
        np.testing.assert_array_equal(run["turbulent_injected"], 0.)
        for k in ("turbulent_dissipated", "turbulent_wakes", "turbulent_dropout"):
            self.assertGreater(run[k][-1], 0.)
        self.assertGreater(run["mix_radiated"][-1], run["turbulent_dropout"][-1])
        np.testing.assert_allclose(run["turbulent_residual"], 0.,
                                   atol=1.e-12*run["turbulent_wakes"][-1])
        np.testing.assert_allclose(run["residual"], 0., atol=1.e-11)
        self.assertLess(max(check_budgets(run).values()), 1.e-10)
        zone = region_budget(run, "contact")
        np.testing.assert_allclose(zone["energy"], zone["thermal"]+zone["turbulent"]
                                   +zone["kinetic"]+zone["potential"], atol=1.e-13)
        self.assertGreater(zone["turbulent"].sum(), 0.)

    def test_refine_a_stretched_cloud_and_turbulent_wind(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from rincewind.bubble import bubble
        from rincewind.cloud_laws import MixingParcel
        from rincewind.clouds import Clouds
        from rincewind.feedback import Wake
        from rincewind.refine import refine

        clouds = Clouds(.001, .3, 1.e-5, .01, launch_inner=.8, law=MixingParcel(stretch=1.))
        with TemporaryDirectory() as tmp:
            parent = Path(tmp)/"parent"
            coarse = bubble(.1, 50., 5., n=16, end=.05, frames=1, checkpoint=parent,
                            clouds=clouds, wake=Wake(), confinement=True,
                            turbulence=Cascade(fraction=.1, length=.1, ejecta_drag=1.))
            fine = refine(parent/"00001.npz", n=32, end=.06, frames=1, checkpoint=Path(tmp)/"fine")
        for key in ("cloud_surface", "turbulent_energy"):
            np.testing.assert_allclose(fine[key][0].reshape(-1, 2).sum(axis=1), coarse[key][-1])
            self.assertGreater(fine[key][-1].sum(), 0.)
        self.assertGreater(coarse["turbulent_ejecta_drag"][-1], 0.)
        np.testing.assert_allclose(fine["turbulent_ejecta_drag"][0], coarse["turbulent_ejecta_drag"][-1])
        np.testing.assert_allclose(fine["turbulent_residual"], 0., atol=1.e-11)
        np.testing.assert_allclose(fine["residual"], 0., atol=1.e-9)

    def test_cold_shell_can_have_large_turbulent_pressure(self):
        import jax.numpy as jnp
        from rincewind.budgets import locate
        from rincewind.physics import Cooling

        # Waves travel with total stress. T uses just the thermal part.
        x = jnp.arange(1., 7.)
        q = jnp.array([[1., 4., 1., 1.], [1., 4., 1., 1.], [1., 2., 4., 1.],
                       [10., 0., 4., 0.], [1., 0., 4., 0.]])
        pturb = jnp.array([0., 0., 3., 3., 0.])
        faces, fed = locate(x, q, 1, Cooling.power_law(1., 0., .1), 1., pturb=pturb)
        np.testing.assert_array_equal(faces, [1, 2, 3, 4, 3])
        self.assertTrue(fed)

    def test_rarefaction_limit_thermalizes_excess_K(self):
        import jax
        import jax.numpy as jnp
        from rincewind import advance, stirred

        x = jnp.linspace(1., 2., 9)
        g = stirred.grid(x, (0., 1.), None)
        v = -5.+8.*jax.nn.sigmoid((g.center-1.5)/.1)
        M = g.volume
        K = .99*1.5*M
        U = jnp.column_stack((M, M*v, M*(1.5+.5*v*v), M, K, .1*K, jnp.zeros((8, 3))))
        dt = .35/8./(jnp.sqrt(5./3.)+abs(v).max())

        @jax.jit
        def step(U):
            return advance.hydro_step(U, x, x, dt, (0., 1.), None, jnp.zeros((8, 6)),
                                      turbulence=Cascade())
        final, flux, _, ok, _ = step(U)
        internal = final[:, 2]-.5*final[:, 1]**2/final[:, 0]
        energy, work, limited = final[:, 4], final[:, 6], final[:, -1]
        self.assertTrue(ok)
        self.assertGreater(((energy+limited)/internal)[1:-1].max(), 1.)
        self.assertLess((energy/internal).max(), .99+1.e-14)
        np.testing.assert_allclose(energy-K+jnp.diff(flux[:, 4]), work-limited, atol=1.e-14)

    def test_cloud_wake_cannot_diffuse_into_pristine_upstream_wind(self):
        from rincewind.cc85 import profile
        from rincewind.clouds import Clouds
        from rincewind.feedback import Wake
        from rincewind.physics import Cooling

        mass = 4*np.pi

        def initial(r, q):
            flow = profile(r, 1., mass, 2.*mass)
            return np.column_stack([flow[k] for k in ("rho", "velocity", "pressure")])

        # Align both boundaries of the cloud source with cell faces.
        clouds = Clouds(.2*mass, .2, 1.e-4, 3.e-4, launch_inner=2., launch_outer=2.25)
        run = simulate(mass, 0., 2.*mass, fixed=True, perturb=initial, clouds=clouds,
                       rin=1.e-4, rsrc=1., rout=8.75, n=128, end=10., frames=10,
                       cooling=Cooling.power_law(.0015, -.7, clouds.temperature),
                       turbulence=Cascade(mixing=.33), wake=Wake())
        x = run["edges"][-1]
        np.testing.assert_array_equal(run["turbulent_energy"][:, x[1:] <= 2.], 0.)
        for key in ("turbulent_power", "turbulent_k_power"):
            np.testing.assert_array_equal(run[key][:, x <= 2.], 0.)
            self.assertGreater(abs(run[key]).max(), 0.)
        # Stationary solution without diffusion, see docs/cascade-tests.md.
        escape = np.diff(run["cold_outward"][-2:, 0])[0]/mass
        self.assertAlmostEqual(escape, .46862, delta=.01)
        self.assertAlmostEqual(run["sigma"][-1].max(), .065, delta=.004)
        np.testing.assert_allclose(run["turbulent_residual"], 0., atol=1.e-12)
