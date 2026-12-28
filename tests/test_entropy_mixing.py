"""Entropy-driven turbulent flux, reversible work and its wind integration."""

from pathlib import Path
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.linalg import expm

from rincewind import cascade, stirred
from rincewind.clouds import Clouds
from rincewind.feedback import Wake
from rincewind.geometry import Flared
from rincewind.physics import GAMMA
from rincewind.radhydro import CloudSeed, Displacement, Medium, WakeStress, Wind, hydrogen
from rincewind.radhydro import entropy_mixing as mixing

step = jax.jit(mixing.step, static_argnames="model")


def planar(edges):
    return stirred.Grid(edges, .5*(edges[1:]+edges[:-1]), np.diff(edges),
                        np.ones_like(edges), np.zeros(len(edges)-1))


def initial(g, rho, p, k, length=1.):
    m = rho*g.volume
    U = np.column_stack((m, 0.*m, p*g.volume/(GAMMA-1)+m*k, 0.*m))
    return U, np.column_stack((m*k, m*k*length)), np.zeros((len(m), 1))


def adiabat(g, U, KL):
    heat = U[:, 2]-KL[:, ::2].sum(1)
    return ((GAMMA-1.)*heat/g.volume)**(1./GAMMA)*g.volume/U[:, 0]


class EntropyMixingTests(unittest.TestCase):
    def test_excludes_other_flux_laws_and_displaced_volume(self):
        for eddies in (None, cascade.Cascade(), cascade.Cascade(mixing=.3, flux_memory=True)):
            with self.assertRaisesRegex(ValueError, "positive Cascade.mixing"):
                Medium(turbulence=eddies, entropy_mixing=True)
        eddies = cascade.Cascade(mixing=.3, separate_wakes=True)
        with self.assertRaisesRegex(ValueError, "dilute cloud volumes"):
            Medium(turbulence=eddies, entropy_mixing=True, displacement=Displacement(1.e23))
        with self.assertRaisesRegex(ValueError, "separate_wakes"):
            Medium(turbulence=cascade.Cascade(mixing=.3), entropy_mixing=True, stress=WakeStress(.7, 1.))
        with self.assertRaisesRegex(ValueError, "separate_wakes"):
            Medium(turbulence=cascade.Cascade(mixing=.3), entropy_mixing="separate")
        with self.assertRaisesRegex(ValueError, "entropy_mixing"):
            Medium(turbulence=eddies, entropy_mixing="false")

    def test_temperature_falls_but_adiabat_can_rise_fall_or_stay_constant(self):
        g = planar(np.linspace(0., 1., 33))
        rho = np.exp(-g.center)
        model = cascade.Cascade(mixing=.3, decay=0.)
        for slope in (0., .2, -.2):
            p = (rho*np.exp(slope*g.center))**GAMMA
            self.assertTrue(np.all(np.diff(p/rho) < 0.))
            U, KL, J = initial(g, rho, p, 1.5)
            new, eddies, memory, H, work, _ = step(model, g, U, KL, J, .005)
            if slope == 0.:
                assert_allclose(new, U, rtol=2.e-15)
                assert_allclose(eddies, KL, rtol=2.e-15)
                assert_allclose(memory, 0., atol=1.e-16)
            else:
                self.assertTrue(np.all(slope*H[1:-1] < 0.))
                self.assertTrue(np.all(slope*work < 0.))
                self.assertTrue(np.all(slope*memory < 0.))

    def test_strong_contrasts_conserve_the_adiabat_and_increase_entropy(self):
        rng = np.random.default_rng(17)
        g = planar(np.r_[0., np.cumsum(10.**rng.uniform(-1., 1., 96))])
        rho, p, k = 10.**rng.uniform(-3., 3., (3, 96))
        k *= 1.e-4*p/rho
        k[3] = 0.
        U, KL, J = initial(g, rho, p, k)
        m = U[:, 0]
        J[:, 0] = m*rng.uniform(-.2, .2, len(m))
        J[3, 0] = 0.
        KL = np.column_stack((.7*KL, .3*KL*[1., .1]))
        model = cascade.Cascade(mixing=1.e8, decay=0., separate_wakes=True)
        new, after, memory, H, work, _ = step(model, g, U, KL, J, 1.e6)
        assert_array_equal(H[3:5], 0.)
        assert_allclose(new[:, 2], U[:, 2]-np.diff(H), rtol=3.e-14)
        assert_allclose(after[:, ::2].sum(1), m*k+work, rtol=3.e-14)
        self.assertTrue(np.all(after >= .5*KL))
        assert_allclose(after[:, 3], .1*after[:, 2], rtol=3.e-14)
        s, t = adiabat(g, U, KL), adiabat(g, new, after)
        w, v = J[:, 0]/m, memory[:, 0]/m
        assert_allclose(m @ t, m @ s, rtol=3.e-14)
        self.assertGreater(m @ (np.log(t/s)-.5*(v*v-w*w)), 0.)
        self.assertLessEqual(abs(v).max(), mixing.LIMIT)

    def test_compressive_shock_blocks_even_an_existing_heat_flux(self):
        g = planar(np.arange(17.))
        left = g.center < 8.
        rho = np.where(left, 1., 3.)
        U, KL, J = initial(g, rho, np.where(left, .5, 6.), .15)
        v = np.where(left, 3., 1.)
        U[:, 1] = U[:, 0]*v
        U[:, 2] += .5*U[:, 0]*v*v
        J[:, 0] = -.1*U[:, 0]
        model = cascade.Cascade(mixing=.3, decay=0.)
        _, _, _, H, _, _ = step(model, g, U, KL, J, .1)
        self.assertLess(H[4], 0.)
        self.assertEqual(H[8], 0.)

    def test_directional_work_preserves_axial_weights_and_transverse_excess(self):
        g = planar(np.arange(33.))
        p = np.exp(-g.center/8.)
        U, KL, J = initial(g, 1., p, .003*p)
        KL = np.column_stack((.2*KL, .8*KL*[1., .01]))
        model = cascade.Cascade(mixing=1.e8, decay=0., separate_wakes=True)
        J[:, 0] = .18*np.sign(g.center-16.)
        f = np.linspace(0., 1., 32)
        new, after, memory, H, work, _, direction = step(model, g, U, KL, J, 1.e6, axial=f)
        self.assertLess(work.min(), 0.)
        self.assertGreater(work.max(), 0.)
        assert_allclose(new[:, 2], U[:, 2]-np.diff(H), rtol=3.e-14)
        assert_allclose(cascade.energy(after), cascade.energy(KL)+work, rtol=3.e-14)
        gain = after[:, 0]/KL[:, 0]
        self.assertGreaterEqual(gain.min(), .5)
        assert_allclose(direction*after[:, 2], gain*f*KL[:, 2], rtol=3.e-14)
        excess = np.maximum(1.-3.*f, 0.)*KL[:, 2]
        assert_allclose(np.maximum(1.-3.*direction, 0.)*after[:, 2], excess, atol=1.e-17)
        assert_allclose(after[:, 3], .01*after[:, 2], rtol=3.e-14)
        s, t = adiabat(g, U, KL), adiabat(g, new, after)
        assert_allclose(t.sum(), s.sum(), rtol=3.e-14)
        self.assertGreater(np.sum(np.log(t/s))-.5*np.sum(memory**2-J**2), 0.)

        scalar = step(model, g, U, KL, J, 1.e6)
        isotropic = step(model, g, U, KL, J, 1.e6, axial=np.full(32, 1./3.))
        for a, b in zip(scalar, isotropic[:-1], strict=True):
            assert_allclose(a, b, rtol=3.e-14)
        assert_array_equal(isotropic[-1], 1./3.)

    def test_purely_transverse_wakes_cannot_mix_along_the_tube(self):
        g = planar(np.arange(5.))
        U, KL, J = initial(g, 1., 1.+g.center, .1)
        KL = np.column_stack((0.*KL, KL))
        J += .1
        model = cascade.Cascade(mixing=.3, decay=0., separate_wakes=True)
        new, eddies, memory, H, work, _, axial = step(model, g, U, KL, J, 1., axial=np.zeros(4))
        assert_array_equal(new, U)
        assert_array_equal(eddies, KL)
        for value in (memory, H, work, axial):
            assert_array_equal(value, 0.)
        # Pure transverse injection doubles K, leaving the axial variance fixed.
        assert_allclose(mixing.dilute(J, KL, 2.*KL, axial=np.ones(4), next_axial=np.full(4, .5)), J)
        assert_allclose(mixing.dilute(J, KL, 2.*KL, axial=np.ones(4)), J/np.sqrt(2.))

    def test_separate_currents_can_cancel_and_relax_at_different_rates(self):
        g = planar(np.arange(9.))
        U, KL, _ = initial(g, 1., 1., 3.)
        KL = np.column_stack((.5*KL, .5*KL*[1., .01]))
        J = U[:, :1]*[.12, -.12]
        model = cascade.Cascade(mixing=.3, decay=0., separate_wakes=True)
        p = mixing.powers(model, g, U, KL, J)
        self.assertGreater(p["turbulent_power_stellar"][4], 0.)
        assert_allclose(p["turbulent_power_stellar"], -p["turbulent_power_wake"])
        new, after, j, H, work, _ = step(model, g, U, KL, J, .2)
        assert_allclose(H, 0., atol=1.e-16)
        assert_allclose(work, 0., atol=1.e-16)
        assert_allclose(new, U)
        assert_allclose(after, KL)
        self.assertGreater(j[4, 0], 10.*abs(j[4, 1]))
        assert_allclose(mixing.dilute(J, KL, KL*[1., 1., 4., 4.]), J*[1., .5])

        # The weak steady gradient tests the partial fluxes even when
        # a cell is one hundred wake lengths wide.
        slope = .0001
        U, _, _ = initial(g, 1., np.exp(GAMMA*slope*g.center), 3.)
        D = model.mixing*np.sqrt(3.)*np.array([1., .01])
        c = np.sqrt(2.)
        u = 4.*D.sum()/(c+np.hypot(c, 4.*D.sum()))
        p = mixing.powers(model, g, U, KL, -u*U[:, :1]*slope*D)
        h = GAMMA*np.exp(GAMMA*slope*g.edge[1:-1])/(GAMMA-1.)
        for i, name in enumerate(("stellar", "wake")):
            assert_allclose(p["turbulent_power_"+name][1:-1], -h*slope*D[i], rtol=1.e-8)

    def test_separate_currents_compete_for_one_work_and_entropy_budget(self):
        rng = np.random.default_rng(14)
        g = planar(np.r_[0., np.cumsum(10.**rng.uniform(-1., 1., 64))])
        rho, p, k = 10.**rng.uniform(-1., 1., (3, 64))
        U, KL, _ = initial(g, rho, p, k*p/rho*1.e-3)
        m = U[:, 0]
        f, angle = rng.uniform(0., 1., (2, 64, 1))
        f[4:6, 0] = [1., 0.]
        KL = np.column_stack((KL*f, KL*(1.-f)*[1., .001]))
        J = .199*m[:, None]*np.column_stack((np.sin(2.*np.pi*angle), np.cos(2.*np.pi*angle)))
        model = cascade.Cascade(mixing=1.e8, separate_wakes=True, decay=0.)
        new, kl, j, H, work, _, a = step(model, g, U, KL, J, 1.e6, axial=rng.random(64))
        self.assertEqual(H[5], 0.)  # The populations on opposite sides are disjoint.
        assert_allclose(new[:, 2], U[:, 2]-np.diff(H), rtol=3.e-14)
        assert_allclose(cascade.energy(kl), cascade.energy(KL)+work, rtol=3.e-14)
        self.assertTrue(np.all(kl >= .5*KL))
        s, t = adiabat(g, U, KL), adiabat(g, new, kl)
        assert_allclose(m @ t, m @ s, rtol=3.e-14)
        self.assertGreater(m @ (np.log(t/s)-.5*(j*j-J*J).sum(1)/m**2), 0.)
        self.assertLessEqual((np.linalg.norm(j, axis=1)/m).max(), mixing.LIMIT+1.e-15)
        p = mixing.powers(model, g, new, kl, j, axial=a)
        assert_allclose(p["turbulent_power_stellar"]+p["turbulent_power_wake"],
                        p["turbulent_power"], atol=1.e-14)
        self.assertTrue(np.all(abs(p["turbulent_power"]) <= p["turbulent_heat_cap"]*(1.+1.e-14)))

    def test_two_turnover_times_reproduce_the_coupled_weak_mode(self):
        g = planar(np.linspace(0., 1., 257))
        model = cascade.Cascade(mixing=1./np.sqrt(3.), decay=0., separate_wakes=True)
        sigma = np.array([.6, .8])
        tau = np.array([.2, .005])
        angle = 2.*np.pi*g.center
        eps, end = 1.e-5, .55
        U, _, _ = initial(g, 1., (1.+eps*np.cos(angle))**GAMMA, 1.5)
        K = 1.5*U[:, :1]*sigma**2
        KL = np.stack((K, K*sigma*tau), axis=2).reshape(-1, 4)

        def evolve(_, state):
            return mixing.step(model, g, *state, end/1024)[:3]

        u, k, j = jax.lax.fori_loop(0, 1024, evolve, (U, KL, np.zeros_like(K)))
        amplitude = np.r_[np.mean((adiabat(g, u, k)-1.)*np.cos(angle)),
                          np.mean(j/u[:, :1]*np.sin(angle[:, None]), axis=0)]
        a, b = 2.*np.pi*sigma
        rates = np.array([[0., -a, -b], [a, -1./tau[0], 0.], [b, 0., -1./tau[1]]])
        assert_allclose(2.*amplitude/eps, expm(rates*end)[:, 0], atol=.01)

    def test_weak_mode_in_wave_and_diffusion_limits(self):
        g = planar(np.linspace(0., 1., 257))
        mode = np.cos(2*np.pi*g.center)
        model = cascade.Cascade(mixing=1./np.sqrt(3.), decay=0.)
        for tau, end, tol in ((.001, 2., 3.e-4), (.2, .55, .02)):
            start = initial(g, 1., (1.+.0001*mode)**GAMMA, 1.5, tau)

            def evolve(_, state):
                return mixing.step(model, g, *state, end/2048)[:3]

            U, KL, _ = jax.lax.fori_loop(0, 2048, evolve, start)
            root = np.emath.sqrt(1.-(4*np.pi*tau)**2)
            a, b = (-1.+root)/(2*tau), (-1.-root)/(2*tau)
            exact = ((a*np.exp(b*end)-b*np.exp(a*end))/(a-b)).real
            amplitude = 2.*np.mean((adiabat(g, U, KL)-1.)*mode)/.0001
            assert_allclose(amplitude, exact, atol=tol)

    def test_weak_eddies_at_large_flux_do_not_amplify_short_waves(self):
        # Periodic, sigma/c = .001. Freezing sigma during the work update
        # amplifies this mode by 26% even with a smooth interface carrier.
        g = planar(np.arange(23.))
        k = 1.5e-6*(1.+1.e-7*np.cos(6.*np.pi*np.arange(16)/16))
        U, KL, J = initial(planar(np.arange(17.)), 1., .6-1.e-6, k)
        model = cascade.Cascade(mixing=1.e20, decay=0.)

        def evolve(_, state):
            padded = [jnp.pad(x, ((3, 3), (0, 0)), mode="wrap") for x in state]
            new = mixing.step(model, g, *padded, .4/mixing.SIGNAL)
            return tuple(x[3:-3] for x in new[:3])

        _, eddies, _ = jax.lax.fori_loop(0, 1024, evolve, (U, KL, J+.19))
        self.assertLess(np.std(eddies[:, 0]), np.std(k))

    def test_delayed_cloud_wakes_on_moving_grid_restart(self):
        self.check_restart()

    def test_directional_wakes_in_moving_tube_restart(self):
        self.check_restart(WakeStress(.84, 4.6), "separate")

    def check_restart(self, stress=None, entropy=True):
        R = 3.e18
        eddies = cascade.Cascade(.1, R/10, mixing=.3, separate_wakes=True, ejecta_drag=1. if stress else 0.)
        medium = Medium(clouds=Clouds(0., 2.e6, 1.e29, 7.e11), wake=Wake(),
                        turbulence=eddies, cascade_delay=True, entropy_mixing=entropy, stress=stress)
        wind = Wind(np.linspace(0., 2*R, 11), R, hydrogen(), medium=medium, mode="cie",
                    mass=1.e19, power=1.e34, material_face=5, material_cells=1,
                    geometry=Flared(R, R, omega=np.pi) if stress else None)
        cold = 1.e-26*(wind.inputs.grid.center > R) if stress else 1.e-26
        s = wind.initial(.2, 2.e6, 1.e7, clouds=CloudSeed(cold), eddies=(1.e6, R/20))
        mid = wind.advance(s, 2.e10)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"wind.npz"
            wind.save(mid, path)
            resumed = wind.resume(path)
        state = wind.advance(mid, 3.e10)
        for x, y in zip(jax.tree.leaves(state), jax.tree.leaves(wind.advance(resumed, 3.e10)), strict=True):
            assert_array_equal(x, y)
        profile = wind.profile(state)
        self.assertGreater(profile["k_wake"].max(), 0.)
        self.assertGreater(profile["pressure"].min(), 0.)
        self.assertGreater(np.max(abs(profile["entropy_work_rate"])), 0.)
        self.assertTrue(np.all(abs(profile["turbulent_power"]) <= profile["turbulent_heat_cap"]))
        self.assertFalse(profile["turbulent_flux_clipped"].any())
        self.assertNotEqual(wind.transfers(state)["entropy_work"], 0.)
        if entropy == "separate":
            assert_allclose(profile["turbulent_power_stellar"]+profile["turbulent_power_wake"],
                            profile["turbulent_power"])
        if stress:
            self.assertGreater(wind.transfers(state)["ejecta_drag"], 0.)
            self.assertTrue(np.any(profile["sigma_axial"] > profile["sigma_transverse"]))
        for key in ("energy", "turbulent_energy"):
            assert_allclose(wind.residuals(state)[key]/(s.initial[2]+state.source[2]), 0., atol=2.e-12)
