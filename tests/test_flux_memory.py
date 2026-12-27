"""Finite-speed turbulent signals, conserved energies and checkpoint state."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from examples.stellar_precursor import MASS, response, wind
from rincewind import cascade, flux_memory as flux, stirred
from rincewind.bubble import bubble, compare
from rincewind.clouds import Clouds
from rincewind.feedback import Wake


def planar(n):
    x = jnp.arange(n+1)/n
    return stirred.Grid(x, .5*(x[1:]+x[:-1]), jnp.diff(x), jnp.ones(n+1), jnp.zeros(n))


def evolve(model, grid, gas, eddies, dt, steps):
    def step(i, state):
        return flux.step(model, grid, *state, dt)[:3]
    J = jnp.zeros((len(gas), model.flux_width))
    return jax.lax.fori_loop(0, steps, step, (gas, eddies, J))


class FiniteSpeed(unittest.TestCase):
    def test_pressure_heating_redistributes_covariance(self):
        # One quarter of K remains, so the radial speed halves.
        kl = jnp.array([[1., 2., 3., .3]])
        j = jnp.array([[6., -4., -2., -.3]])
        result = flux.pressure_limit(j, kl, jnp.array([12.]))
        assert_allclose(result, [[1.5, -.5, -.25, -.0375]])

    def test_weak_thermal_modes_including_unresolved_scattering_length(self):
        # Unit radial velocity dispersion, zero initial flux, insulated ends.
        model = cascade.Cascade(mixing=1/np.sqrt(3.), decay=0., flux_memory=True)
        g = planar(256)
        m = g.volume
        mode = jnp.cos(2.*jnp.pi*g.center)
        gas = jnp.column_stack((m, 0.*m, m*(6.5+.01*mode), 0.*m))
        for tau, end, tol in ((.001, 2., 2.e-4), (.2, .55, .014)):
            KL = cascade.inject(1.5*m, tau)
            U, K, _ = evolve(model, g, gas, KL, end/2048, 2048)
            root = np.emath.sqrt(1.-(4*np.pi*tau)**2)
            a, b = (-1.+root)/(2.*tau), (-1.-root)/(2.*tau)
            expected = ((a*np.exp(b*end)-b*np.exp(a*end))/(a-b)).real
            measured = 2.*jnp.mean((U[:, 2]/m-6.5)*mode)/.01
            assert_allclose(measured, expected, atol=tol)
            assert_allclose(U[:, 2].sum(), gas[:, 2].sum(), rtol=2.e-14)
            assert_array_equal(K, KL)

    def test_unrelated_new_eddies_damp_a_maintained_heat_flux(self):
        # Restore the same profiles after each step. Only the covariance persists.
        g = planar(64)
        m, gradient, length = g.volume, .01, .1
        U = jnp.column_stack((m, 0.*m, m*(6.5+gradient*g.center), 0.*m))
        KL = cascade.inject(1.5*m, length)
        model = cascade.Cascade(mixing=.33, decay=.5, flux_memory=True)

        def step(i, J):
            return flux.step(model, g, U, KL, J, .00025)[2]

        J = jax.lax.fori_loop(0, 2000, step, jnp.zeros((len(m), 3)))
        D = model.mixing*np.sqrt(3.)*length
        expected = -D*gradient/(1.+3.*model.decay*model.mixing)
        assert_allclose(J[32, 0]/m[32], expected, rtol=.004)

    def test_counterflow_keeps_pressure_lengths_and_origin(self):
        g = planar(64)
        m = g.volume
        k = .5-.25*jnp.cos(10.*g.center)
        f = jnp.clip(3.*jnp.sin(20.*g.center), 0., 1.)
        s, w = .2+.15*g.center, .01+.003*jnp.cos(10.*g.center)
        KL = m[:, None]*jnp.column_stack((f*k, f*k*s, (1.-f)*k, (1.-f)*k*w))
        gas = jnp.column_stack((m, 0.*m, m, 0.*m))
        model = cascade.Cascade(mixing=.33, decay=0., separate_wakes=True, flux_memory=True)
        # Oversized steps also exercise the shared carrier limit.
        U, A, J = evolve(model, g, gas, KL, .05, 75)
        assert_allclose(U, gas, rtol=2.e-13)
        assert_allclose(A.sum(0), KL.sum(0), rtol=2.e-13)
        assert_array_equal(A[KL == 0.], 0.)
        self.assertGreater(abs(A-KL).sum()/KL.sum(), .01)
        for j, L in ((0, s), (2, w)):
            active = KL[:, j] > 0.
            scale = A[active, j+1]/A[active, j]
            self.assertGreaterEqual(scale.min(), L.min()-1.e-14)
            self.assertLessEqual(scale.max(), L.max()+1.e-14)
        self.assertTrue(jnp.all(flux.powers(model, g, U, A, J)["turbulent_flux_ratio"] < 1.))

    def test_new_wakes_preserve_a_uniform_stellar_length(self):
        g = planar(32)
        m = g.volume
        KL = cascade.inject(m*(.2+.1*g.center), .3, separate=True)
        U = jnp.column_stack((m, 0.*m, m, 0.*m))
        model = cascade.Cascade(mixing=.33, decay=0., separate_wakes=True, flux_memory=True)
        U, A, J = evolve(model, g, U, KL, .01, 12)
        self.assertGreater(abs(J[:, 1]).max(), 0.)
        # Turn some of the heat into wakes. Stellar K now has a different share
        # of the same flux, but every stellar eddy still has the same length.
        wake = jnp.where(g.center > .5, A[:, 0], 0.)
        A = A.at[:, 2:].set(cascade.inject(wake, .01))
        _, after, _, _, _ = flux.step(model, g, U, A, J, .01)
        assert_allclose(after[:, 1], .3*after[:, 0], rtol=1.e-13)
        assert_allclose(after[:, 3], .01*after[:, 2], rtol=1.e-13)

    def test_wind_off_comparison_checks_option_names(self):
        base = dict(injection=0., turbulence_parameters=[1.])
        with self.assertRaisesRegex(ValueError, "matching"):
            compare(dict(base, turbulence_names=["flux_memory"]),
                    dict(base, turbulence_names=["separate_wakes"]))

    def test_moving_shock_blocks_even_a_preexisting_excess_flux(self):
        with self.assertRaises(ValueError):
            cascade.Cascade(flux_memory=True)
        g = planar(16)
        model = cascade.Cascade(mixing=.1, decay=0., flux_memory=True)
        left = g.center < .5
        rho, p = jnp.where(left, 1., 3.), jnp.where(left, .6, 6.6)
        m = g.volume*rho
        KL = cascade.inject(.45*m*rho**(2./3.), .15*rho**(-1./3.))
        for boost in (-4., 0., 4.):
            v = boost+jnp.where(left, 3., 1.)
            U = jnp.column_stack((m, m*v, 1.5*p*g.volume+.5*m*v*v, 0.*m))
            J = -jnp.ones((len(m), model.flux_width))
            face = flux.powers(model, g, U, KL, J)
            self.assertTrue(face["turbulent_flux_clipped"].all())
            self.assertTrue(face["turbulent_blocked"][8])
            self.assertTrue(jnp.all(abs(face["turbulent_power"]) <= face["turbulent_heat_cap"]))
            self.assertTrue(jnp.all(abs(face["turbulent_k_power"]) <= face["turbulent_k_cap"]))
            gas, energy, _, H, _ = flux.step(model, g, U, KL, J, .02)
            self.assertGreater(abs(H).max(), 0.)
            assert_array_equal(H[8], 0.)
            assert_allclose(gas[:, 2].sum(), U[:, 2].sum(), rtol=2.e-14)
            assert_allclose(energy.sum(0), KL.sum(0), rtol=2.e-14)

    def test_stellar_precursor_and_cold_mass_flux(self):
        run = wind(256, memory=True, wake=True)
        control = wind(256, memory=True, wake=False)
        distance, change = response(run, control)
        self.assertAlmostEqual(distance[-1], 1./64.)
        # Coarse cells retain a small numerical precursor. See the refinement test.
        assert_allclose(change[:, -1], [.2813, .0993], atol=.005)
        escape = np.diff(run["cold_outward"][-2:, 0])[0]/(2.*MASS)
        self.assertAlmostEqual(escape, .18282, delta=.0003)
        before = run["edges"][-1, 1:] <= 2.
        assert_array_equal(run["wake_turbulent_energy"][:, before], 0.)
        self.assertFalse(run["turbulent_flux_clipped"][-1].any())
        assert_allclose(run["turbulent_residual"]/(40.*MASS), 0., atol=2.e-12)
        assert_allclose(run["residual"][:, 2]/(40.*MASS), 0., atol=2.e-12)

    def test_resume_wind_with_two_drivers(self):
        options = dict(n=16, clouds=Clouds(.001, .3, 1.e-5, .01, launch_inner=.8), wake=Wake(),
                       turbulence=cascade.Cascade(.1, .1, mixing=.2, separate_wakes=True, flux_memory=True))

        def run(n, folder=None):
            return bubble(.1, 50., 5., end=.04*n, frames=n, checkpoint=folder, **options)

        whole = run(2)
        with TemporaryDirectory() as tmp:
            run(1, Path(tmp))
            again = run(2, Path(tmp))
        self.assertIn("flux_memory", whole["turbulence_names"])
        self.assertGreater(whole["turbulent_flux_ratio"].max(), 0.)
        for key in ("U", "cold_U", "turbulent_energy", "turbulent_power", "turbulent_flux_ratio"):
            assert_array_equal(whole[key], again[key])
        assert_allclose(again["turbulent_residual"], 0., atol=1.e-11)
        assert_allclose(again["residual"], 0., atol=1.e-9)
