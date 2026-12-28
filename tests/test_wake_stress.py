"""Conservative directional wake energy in fixed and moving tubes."""

from pathlib import Path
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from dust_inputs import plasma
from rincewind import dust, flux_memory, radhydro as rh
from rincewind.cascade import Cascade
from rincewind.clouds import Clouds
from rincewind.feedback import Wake
from rincewind.geometry import Flared
from rincewind.radhydro import gas, stress


class WakeStressTests(unittest.TestCase):
    def test_material_compression_separates_lateral_and_axial_work(self):
        e = np.linspace(0., 3., 7)
        g = gas.grid(e, 1., geometry=Flared(1., 2.))
        h = gas.grid(.8*e, 1., geometry=Flared(1., 2.))
        m = g.volume
        kl = jnp.column_stack((m, .2*m, 3.*m, .3*m))
        F, (after, f, out, _) = jax.jit(stress.advect)(
            g, m, kl, jnp.full_like(m, 1./3.), jnp.ones_like(m), h, jnp.zeros((len(e), 4)), 1.)
        rho = m/h.volume
        assert_array_equal(F, 0.)
        self.assertEqual(out, 0.)
        assert_allclose(after[:, 0]/m, rho**(2./3.))
        assert_allclose(after[:, 2]*f/m, 1./.8**2)
        assert_allclose(after[:, 2]*(1.-f)/m, 2.*rho*.8)
        assert_allclose(after[:, 3]/after[:, 2], .1*rho**(-1./3.))
        # Uniform anisotropy exerts a net force in a widening tube.
        U = jnp.column_stack((m, 0.*m, 5.*m, 0.*m))
        tensor = stress.tensor(g, U, kl, .8)
        F, wall = gas.fluxes(g, U, tensor=tensor)
        assert_allclose(wall-jnp.diff(F[:, 1]), 3.*(1.-3.*.8)*np.diff(g.area))

    def test_return_clock_and_conservative_wake_redistribution(self):
        model = Cascade(decay=.2, growth=.3, separate_wakes=True)
        clock = rh.WakeStress(.8, 2.)
        m = jnp.ones(4)
        K = jnp.array([0., 5., .1, 1.])
        kl = jnp.column_stack((m, m, K, K))
        f = jnp.array([1./3., .9, .4, 0.])
        a = stress.relax(clock, model, m, kl, f, 3.)
        a = stress.relax(clock, model, m, kl, a, 3.)
        assert_allclose(a-1./3., (f-1./3.)/(1.+1.5*np.sqrt(2.*K)))
        for clock, value in ((rh.WakeStress(.8, np.inf), .8),
                             (rh.WakeStress(.8, 1.e-14), 1./3.)):
            driven = stress.deposit(clock, f, m, kl, K, 1.)
            assert_allclose(driven[1:], value)
        # Only transverse energy arrives in cells without prior wakes.
        clock = rh.WakeStress(0., np.inf)
        diluted = jnp.nextafter(K, 0.)
        driven = stress.deposit(clock, f, m, kl, diluted, 1., before=0.*kl)
        assert_array_equal(driven[1:], 0.)
        # Implicit through-flow can exceed the middle cell's inventory.
        kl = kl.at[:, :2].set(0.)
        H = jnp.array([0., 0., 2., 2., 0.])
        a = stress.mix(model, m, kl, f, jnp.column_stack((H, H)), 0.)
        assert_allclose(a @ (K-jnp.diff(H)), f @ K, rtol=2.e-14)
        self.assertTrue(jnp.all((a >= 0.) & (a <= .9)))
        self.assertEqual(a[0], 1./3.)
        # Finite-speed mixing carries the direction at most one face.
        memory = Cascade(mixing=.3, flux_memory=True, separate_wakes=True)
        H *= .01
        f = f.at[2:].set(.25)
        a = stress.mix(memory, m, kl, f, jnp.column_stack((H, H)), 0.)
        assert_allclose(a @ (K-jnp.diff(H)), f @ K, rtol=2.e-14)
        self.assertGreater(a[2], f[2])
        self.assertEqual(a[3], f[3])

    def test_pressure_bound_limits_finite_speed_heat_transfer(self):
        g = gas.grid(np.linspace(0., 3., 7), 1.)
        m = g.volume
        model = Cascade(mixing=.3, flux_memory=True, separate_wakes=True)
        heat = 17./64.
        U = jnp.column_stack((m, 0.*m, m*(1.+heat), 0.*m))
        kl = jnp.column_stack((m, m, 15.*m, 15.*m))/16.
        J = jnp.zeros_like(kl).at[:, 0].set(.5*m*np.sqrt(2./3.)*heat)
        powers = jax.jit(flux_memory.powers, static_argnames="model")
        plain = powers(model, g, U, kl, J)
        biased = powers(model, g, U, kl, J, axial=jnp.full_like(m, 1./15.))
        self.assertFalse(np.any(plain["turbulent_flux_clipped"]))
        self.assertTrue(np.all(biased["turbulent_flux_clipped"]))
        self.assertGreater(biased["turbulent_power"].max(), 0.)
        assert_allclose(biased["turbulent_power"], plain["turbulent_power"]*14./17., rtol=2.e-12)

    def test_signed_flux_keeps_a_pressure_balanced_mixture(self):
        g = gas.grid(np.arange(17.), 1.)
        m = jnp.ones(16)
        g = g._replace(volume=m, area=jnp.ones(17), center=jnp.arange(16.)+.5)
        model = Cascade(decay=0., mixing=.3, flux_memory=True, separate_wakes=True)
        U = jnp.column_stack((m, 0.*m, 1.4*m, 0.*m))
        star = .2+.02*jnp.sin(g.center)
        wake = 1.-star
        f = (.5-star/3.)/wake
        KL = jnp.column_stack((star, 100.*star, wake, 100.*wake))
        J = jnp.zeros_like(KL).at[:, 1].set(.45*np.sqrt(2./3.))
        step = jax.jit(flux_memory.step, static_argnames="model")
        for flux in (J, -J):
            u, k, _, moved, _ = step(model, g, U, KL, flux, .2, axial=f)
            after = stress.mix(model, m, KL, f, moved, .2)
            _, scalar, *_ = step(model, g, U, KL, flux, .2)
            assert_allclose(scalar, k, rtol=1.e-13)
            # S/3 + f W is constant per unit K. An inconsistent transfer
            # of S and f would create pressure gradients in the interior.
            self.assertGreater(abs(k[5, 0]-star[5]), 1.e-5)
            assert_allclose(k[:, 0]/3.+after*k[:, 2], .5*(k[:, 0]+k[:, 2]), rtol=1.e-13)
            assert_allclose(u[1:-1, 2], 1.4, rtol=1.e-13)

    def test_instant_return_selects_original_solver(self):
        with self.assertRaises(ValueError):
            rh.Medium(stress=rh.WakeStress(.8, 1.))
        with self.assertRaises(ValueError):
            rh.WakeStress(1.2, 2.)
        for t in (-1., np.nan):
            with self.assertRaises(ValueError):
                rh.WakeStress(.8, t)
        model = rh.Medium(stress=rh.WakeStress(.9, 0.),
                          turbulence=Cascade(separate_wakes=True))
        w = rh.Wind(np.linspace(0., 2.e18, 6), 1.e18, rh.hydrogen(), mode="cie", medium=model)
        self.assertIsNone(w.initial(1., 1.e5).medium.axial)

    def test_displacement_requires_isotropic_support(self):
        clouds = Clouds(0., 2.e6, 1.e29, 7.e11)
        with self.assertRaisesRegex(ValueError, "isotropic"):
            rh.Medium(clouds=clouds, displacement=rh.Displacement(1.e25),
                      stress=rh.WakeStress(.8, 1.), turbulence=Cascade(separate_wakes=True))

    def test_moving_tube_with_gravity_ions_grains_and_flux_memory(self):
        R = 3.e18  # cm
        net = plasma()
        cross = np.array(net.sigma)
        cross[0, 1] = 2.e-18
        net = net._replace(sigma=cross)
        k = np.full((1, 2, len(net.photon)), 5.e4)
        grains = dust.mixture(net, sizes=2, optics=dust.Optics(np.array([1.e-5]), k, k, .1*k))
        eddies = Cascade(.1, R/10, mixing=.3, separate_wakes=True, flux_memory=True)
        model = rh.Medium(clouds=Clouds(1.e18, 2.e6, 1.e29, 7.e11),
                          turbulence=eddies, wake=Wake(), stress=rh.WakeStress(.8, 1.),
                          dust=grains, ambient_dust=.5, response=1./3.)
        wind = rh.Wind(np.linspace(0., 2*R, 11), R, net, medium=model, mode="nei",
                       mass=1.e19, power=1.e34, photons=1.e42, tube=4, geometry=Flared(R, R, 1.),
                       material_face=5, material_cells=1, potential=lambda r: -8.e12/(1.+r/R))
        start = wind.initial(.2, 2.e6, 1.e7, clouds=rh.CloudSeed(1.e-26), eddies=(1.e6, R/20))
        middle = wind.advance(start, 1.e10)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"stress.npz"
            wind.save(middle, path)
            restored = wind.resume(path)
        state = wind.advance(middle, 2.e10)
        for x, y in zip(jax.tree.leaves(state), jax.tree.leaves(wind.advance(restored, 2.e10))):
            assert_array_equal(x, y)
        self.assertGreater(state.contact_radius, start.contact_radius)
        self.assertGreater(state.ions[:, 1].sum(), 0.)
        self.assertGreater(wind.transfers(state)["wake"], 0.)
        p = wind.profile(state)
        self.assertTrue(np.any(p["sigma_axial"] > p["sigma_transverse"]))
        assert_allclose((p["pressure_axial"]+2.*p["pressure_transverse"])/3., p["total_pressure"])
        assert_allclose(p["sigma_axial"]**2+2.*p["sigma_transverse"]**2, 2.*p["k"])
        err, scale = wind.residuals(state), abs(state.initial)+abs(state.source)
        for name in ("energy", "turbulent_energy"):
            assert_allclose(err[name]/scale[2], 0., atol=2.e-12)
        assert_allclose(err["momentum"]/np.sqrt(scale[0]*scale[2]), 0., atol=2.e-12)
        assert_allclose(err["mass"]/scale[0], 0., atol=2.e-12)
        assert_allclose(err["dust_mass"]/wind.transfers(state)["dust_initial"], 0., atol=2.e-12)
