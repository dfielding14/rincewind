"""Transport and energy budgets of a delayed turbulent cascade in cgs winds."""

from pathlib import Path
import tempfile
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind.cascade import Cascade
from rincewind.clouds import Clouds
from rincewind.feedback import Wake
from rincewind.radhydro import CloudSeed, Medium, WakeStress, Wind, hydrogen, interface, multifluid

R = 3.e18  # cm
edges = np.linspace(0., 2*R, 11)
clouds = Clouds(0., 2.e6, 1.e29, 7.e11)


def fixed_step(wind, s, dt, power=0., mass=0.):
    """Apply stirring and mixing with no gas advection or compression."""
    g, flow = wind.grid(s), np.zeros(len(edges))
    new = s.U.at[:, 2].add(dt*power*g.source)
    new = new.at[:, 0].add(dt*mass*g.source)
    step = jax.jit(multifluid._cascade, static_argnames="model")
    U, extra = step(wind.options.medium.turbulence, g, s.U, g, new,
                    (g, new, flow, flow), s.medium, mass, power, dt)
    return s._replace(U=U, medium=extra)


def energy(extra):
    """Extensive stage energies [erg] by shell and driving population."""
    return np.asarray(extra.KL[:, ::2, None])*np.asarray(extra.stages)


class CascadeDelayTests(unittest.TestCase):
    def test_slow_ejecta_heat_the_gas_without_a_cascade(self):
        model = Cascade(.4, R/10, decay=0., ejecta_drag=1.)
        wind = Wind(edges, R, hydrogen(), mode="cie",
                    medium=Medium(turbulence=model, cascade_delay=True))
        s = wind.initial(.2, 1.e6, eddies=(1.e6, R/20))
        dt, power = 1.e10, 1.e34
        after = fixed_step(wind, s, dt, power, mass=3.e21)
        supplied = dt*power*model.fraction*np.asarray(wind.grid(s).source)
        retained = np.asarray(s.U[:, 0]/after.U[:, 0])
        expected = retained[:, None, None]*energy(s.medium)
        expected[:, 0, 0] += .5*(1.+retained)*supplied
        assert_allclose(energy(after.medium), expected, rtol=2.e-13)
        heat = energy(s.medium).sum()+supplied.sum()-expected.sum()
        self.assertGreater(heat, 0.)
        assert_allclose(wind.transfers(after)["ejecta_drag"], heat, rtol=2.e-13)
        assert_allclose(wind.transfers(after)["dissipated"], heat, rtol=2.e-13)

    def test_heating_lags_periodic_stellar_power(self):
        # A uniform, nonradiating source spanning the whole grid stays at rest.
        # Drive close to equilibrium and compare with the linear response.
        radius, size, v, nH = 1.e22, 1.e18, 1.e6, .2
        law = Cascade(.25, 1.5*size, decay=.0856)
        net = hydrogen()
        mass = nH/net.nuclei[0]*4.*np.pi*radius**3/3.
        k, eps = .5*v*v, law.decay*v**3/size
        X, alpha = 2.85, .01
        period = 2.*np.pi*k/(X*eps)
        z = 1j*X
        exact = 40.5/(z**3+7.5*z**2+27.*z+40.5)
        errors = []
        for n in (32, 64):
            t = np.arange(5*64+1)*period/n
            power = mass*eps/law.fraction*(1.+alpha*np.cos(2.*np.pi*t/period))
            wind = Wind(np.linspace(0., radius, 4), radius, net, age=t, power=power,
                        mode="cie", cie_curve=([1.e3, 1.e9], [0., 0.]),
                        medium=Medium(turbulence=law, cascade_delay=True))
            state = wind.initial(nH, 1.e6, eddies=(v, size))
            heating = []
            for i in range(1, 5*n+1):
                state = wind.advance(state, t[i])
                if i > 4*n:
                    E = np.asarray(state.medium.KL)[0, 0]/np.asarray(state.U)[0, 0]
                    tail = E*np.asarray(state.medium.stages)[0, 0, 2]
                    heating.append((3.*tail/k)**1.5)
            assert_allclose(wind.profile(state)["length_stages"][:, 0, 1], size, rtol=1.e-10)
            phase = 2.*np.pi*np.arange(1, n+1)/n
            gain = 2.*np.mean(heating*np.exp(-1j*phase))/alpha
            errors.append(abs(gain-exact))
        self.assertLess(errors[1], .002)
        self.assertLess(errors[1]/errors[0], .27)

    def test_stellar_source_adds_only_to_first_stage(self):
        model = Cascade(.1, R/10, decay=0.)
        wind = Wind(edges, R, hydrogen(), mode="cie",
                    medium=Medium(turbulence=model, cascade_delay=True))
        eddies = (1.e6, R/20)
        s = wind.initial(.2, 1.e6, eddies=eddies)
        assert_allclose(s.medium.stages, 1./3., rtol=1.e-14)
        plain = Wind(edges, R, hydrogen(), mode="cie", medium=Medium(turbulence=model))
        old = plain.initial(.2, 1.e6, eddies=eddies)
        self.assertIsNone(old.medium.stages)
        assert_array_equal(old.medium.KL, s.medium.KL)
        assert_array_equal(old.U, s.U)

        dt, power = 1.e10, 1.e34
        after = fixed_step(wind, s, dt, power)
        added = dt*power*model.fraction*np.asarray(wind.grid(s).source)
        expected = energy(s.medium)
        expected[:, 0, 0] += added
        assert_allclose(energy(after.medium), expected, rtol=2.e-13)
        assert_allclose(after.medium.KL[:, 1], s.medium.KL[:, 1]+added*model.length, rtol=2.e-13)

    def test_strong_mixing_keeps_disconnected_populations_separate(self):
        model = Cascade(decay=0., mixing=1.e6, separate_wakes=True)
        wind = Wind(edges, R, hydrogen(), mode="cie",
                    medium=Medium(turbulence=model, cascade_delay=True))
        speed = 1.e6*np.array([1, 3, 1, 0, 1, 3, 1, 3, 1, 2])
        s = wind.initial(.2, 1.e6, eddies=(speed, R/5))
        # Quiet shell 3 splits the stars. Shells 7-9 contain only wakes.
        kl = np.array(s.medium.KL)
        kl[7:, 2:] = kl[7:, :2]
        kl[7:, :2] = 0.
        f = np.zeros_like(s.medium.stages)
        f[[0, 2], 0, 0] = f[1, 0, 1] = 1.
        f[4:7, 0, 2] = f[7:, 1, 0] = 1.
        s = s._replace(medium=s.medium._replace(KL=kl, stages=f))
        after = fixed_step(wind, s, 1.e12)
        a = after.medium
        active = kl[:, ::2] > 0.
        assert_array_equal(a.KL[:, ::2] > 0., active)
        assert_allclose(a.stages.sum(-1), active, rtol=2.e-13)
        self.assertTrue(np.all(a.stages >= 0.))
        self.assertGreater(a.stages[0, 0, 1], 0.)
        for block in (slice(0, 3), slice(4, 7), slice(7, 10)):
            assert_allclose(energy(a)[block].sum(0), energy(s.medium)[block].sum(0), rtol=2.e-13)

    def test_cloud_dropout_removes_all_stages_and_part_of_the_new_wake(self):
        model = Medium(clouds=clouds, wake=Wake(), turbulence=Cascade(), cascade_delay=True)
        wind = Wind(edges, R, hydrogen(), mode="cie", medium=model)
        s = wind.initial(.2, 2.e6, 1.e7, clouds=CloudSeed(1.e-26), eddies=(1.e6, R/20))
        exchange = jax.jit(interface.exchange, static_argnames="opt")
        _, _, a, *_ = exchange(wind.inputs, wind.options, wind.grid(s), s.U,
                               s.ions, s.medium, 0., 1.e9)
        b = wind.transfers(s._replace(medium=a))
        self.assertGreater(b["dropout"], 0.)
        self.assertGreater(b["wake"], 0.)
        # Uniform densities give the same removal fraction in each shell.
        removed = b["growth"]/(np.asarray(s.U[:, 0]).sum()+.5*b["shedding"])
        expected = (1.-removed)*energy(s.medium).sum((0, 1))
        expected[0] += (1.-.5*removed)*b["wake"]
        assert_allclose(energy(a).sum((0, 1)), expected, rtol=2.e-13)

    def test_moving_illuminated_wind_with_wake_stress_restarts_exactly(self):
        model = Cascade(.1, R/10, decay=.0856, mixing=.3, separate_wakes=True, flux_memory=True)
        medium = Medium(clouds=clouds, turbulence=model, wake=Wake(), cascade_delay=True,
                        stress=WakeStress(.8, 1.))
        wind = Wind(edges, R, hydrogen(), medium=medium, mass=1.e19, power=1.e34,
                    photons=1.e42, material_face=5, material_cells=1)
        s = wind.initial(.2, 2.e6, 1.e7, clouds=CloudSeed(1.e-26), eddies=(1.e6, R/20))
        assert_array_equal(s.medium.stages[:, 1], 0.)
        mid = wind.advance(s, 1.e10)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"cascade.npz"
            wind.save(mid, path)
            restored = wind.resume(path)
        state = wind.advance(mid, 3.e10)
        resumed = wind.advance(restored, 3.e10)
        for x, y in zip(jax.tree.leaves(state), jax.tree.leaves(resumed), strict=True):
            assert_array_equal(x, y)
        self.assertGreater(state.contact_radius, s.contact_radius)
        self.assertTrue(np.any(state.medium.J != 0.))
        self.assertGreater(state.photons[2].sum(), 0.)
        self.assertGreater(wind.transfers(state)["dissipated"], 0.)
        p = wind.profile(state)
        self.assertTrue(np.any(p["sigma_axial"] > p["sigma_transverse"]))
        self.assertTrue(np.all(p["cascade_rates"].sum(0) > 0.))
        K = p["k_stages"]*np.asarray(state.U[:, 0, None, None])
        self.assertTrue(np.all(K >= 0.))
        assert_allclose(K, energy(state.medium), rtol=2.e-13)
        assert_allclose(K.sum(-1), state.medium.KL[:, ::2], rtol=2.e-13)
        assert_allclose((K*p["length_stages"]).sum(-1), state.medium.KL[:, 1::2], rtol=2.e-13)
        err = wind.residuals(state)
        assert_allclose(err["photons"]/(state.photons.sum(0)+1.), 0., atol=2.e-12)
        for key in ("energy", "turbulent_energy"):
            assert_allclose(err[key]/(s.initial[2]+state.source[2]), 0., atol=2.e-12)
