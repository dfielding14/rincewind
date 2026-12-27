from types import SimpleNamespace
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from dust_inputs import plasma
from rincewind import dust, radhydro as rh
from rincewind.cascade import Cascade
from rincewind.clouds import Clouds, Sizes
from rincewind.feedback import Wake
from rincewind.geometry import Flared
from rincewind.radhydro import interface, multifluid, stripped


class StrippedWindTests(unittest.TestCase):
    def test_moving_tube_budgets_and_restart(self):
        R = 3.e18
        clouds = Clouds(1.e18, 2.e6, Sizes((1.e30, 1.e28), (1., 0.)), 8.e11)
        eddies = Cascade(.1, R/10, mixing=.3, separate_wakes=True, flux_memory=True)
        model = rh.Medium(clouds=clouds, layers=2, implicit=True, cloud_floor=200.,
                          turbulence=eddies, wake=Wake(),
                          internal=rh.CloudTurbulence(3.e5),
                          stripped=rh.StrippedGas(support=.2, stirring=.3, capture=.5, breakup=2.))
        w = rh.Wind(np.linspace(0., 3*R, 7), R, rh.hydrogen(), medium=model,
                    material_face=3, geometry=Flared(R, 5*R, omega=np.pi), tube=4,
                    mass=1.e19, power=1.e34, photons=1.e41, self_light=True)
        seed = rh.CloudSeed([[1.e-25], [0.]], velocity=.5e7, temperature=1.e3)
        first = w.initial(.1, 1.e6, 2.e7, ions=[0., 1.], clouds=seed)
        s = w.advance(first, 1.e9)
        spent = w.transfers(s)
        for name in ("stripped", "entrained", "stirring", "internal_drive", "born"):
            self.assertGreater(spent["parcel_"+name][0], 0.)
        self.assertGreater(s.medium.cold[1, :, 0].sum(), 0.)
        self.assertGreater(spent["mixing_loss"], 0.)
        r = w.residuals(s)
        for i, name in enumerate(["mass", "momentum", "energy"]):
            assert_allclose(r[name]/first.initial[i], 0., atol=2.e-12)
        for name in ("internal_energy", "turbulent_energy"):
            assert_allclose(r[name]/first.initial[2], 0., atol=2.e-12)
        assert_allclose(r["photons"]/s.photons.sum(), 0., atol=2.e-12)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"wind.npz"
            w.save(s, path)
            end = w.advance(s, 2.e9)
            restart = w.advance(w.resume(path), 2.e9)
            for x, y in zip(jax.tree.leaves(end), jax.tree.leaves(restart)):
                assert_array_equal(x, y)


class ParcelTests(unittest.TestCase):
    def test_zero_count_tail_returns_its_tracer_without_limiting_the_step(self):
        clouds = Clouds(0., 0., Sizes([1.e38, 1.e37], [1., 0.]), 8.e11)
        model = rh.Medium(clouds=clouds, stripped=rh.StrippedGas(capture=.8, breakup=2.))
        wind = rh.Wind([0., 1.e18, 3.e18], 1.e18, rh.hydrogen(), medium=model)
        seed = rh.CloudSeed(1.e-26, 1.e6, temperature=[[1.e3], [1.e5]])
        state = wind.initial(.1, 1.e6, 1.e7, clouds=seed)
        # A long upwind tail still carries mass after its cloud count underflows.
        C = state.medium.cold
        trace = C.at[:, 0].multiply(1.e-304).at[:, 0, 4].set(0.)
        trace = trace.at[:, 0, 3].set(trace[:, 0, 0])

        @jax.jit
        def exchange(cold):
            return interface.exchange(wind.inputs, wind.options, wind.grid(state), state.U,
                                      state.ions, state.medium._replace(cold=cold), 0., 1.e7)

        control = exchange(C.at[:, 0].set(0.))
        U, _, extra, _, peak, _ = exchange(trace)
        self.assertLess(peak, 1.)
        assert_array_equal(peak, control[4])
        assert_array_equal(extra.cold[:, 1], control[2].cold[:, 1])
        assert_array_equal(extra.cold[:, 0], 0.)
        assert_allclose(U[0, 3]/trace[:, 0, 0].sum(), 1., rtol=1.e-14)

    def test_reject_ambiguous_streams_and_energy_sources(self):
        gas = Clouds(0., 0., Sizes([100., 10.], [.5, .5]), 1.)
        with self.assertRaisesRegex(ValueError, "zero launch weights"):
            rh.Medium(clouds=gas, stripped=rh.StrippedGas())
        clouds = replace(gas, mass=Sizes([100., 10.], [1., 0.]))
        for settings in [dict(support=.3), dict(stirring=.4)]:
            with self.assertRaises(ValueError):
                rh.Medium(clouds=clouds, stripped=rh.StrippedGas(**settings))
        for settings in [dict(support=.8, stirring=.3), dict(contrast=1.), dict(breakup=-1.)]:
            with self.assertRaises(ValueError):
                rh.StrippedGas(**settings)

    def test_frontal_impulse_for_both_directions(self):
        law = rh.StrippedGas(capture=.8)
        state = SimpleNamespace(inv_cool=3., inv_mix=1.,
                                slip=jnp.array([2., -3., 0.]), drag=jnp.array([5., -7., 0.]))
        rates = law.front(state, None, None)
        assert_allclose(rates.grow, [1.5, 1.4, 0.])
        assert_allclose(rates.drag+state.slip*rates.grow, state.drag)
        state.inv_cool = 0.
        assert_allclose(law.front(state, None, None).drag, state.drag)

    def test_birth_and_return_with_distinct_passive_labels(self):
        model = rh.Medium(clouds=Clouds(0., 0., Sizes([1., .1], [1., 0.]), 1.),
                          stripped=rh.StrippedGas(dispersal=0., breakup=2.))
        g = SimpleNamespace(volume=jnp.ones(1), phi=jnp.array([-2.]))
        # Wind and parent have density contrast 100 and opposite labels.
        hot = jnp.array([[1., 10., 150.+50.-2., 1.]])
        c = jnp.array([[[1., 0., 2.5-2., 0., 1., 0., 1., 2.5]], [[0.]*8]])
        state = stripped.State(hot, jnp.array([[1., 0.]]), c, jnp.zeros((1, 2)), None)
        new, (b, _), peak = stripped._stage(g, model, state, .001, None)
        self.assertLess(peak, .5)
        p, tail = new.cold[:, 0]
        assert_allclose(p[4], 1.+2.*float(b.stripped.sum()))
        assert_allclose(tail[4], tail[0]/.1)
        assert_allclose(tail[1]/tail[0], 10./11.)
        assert_allclose(tail[5:7]/tail[0], [1./11., 10./11.])
        assert_allclose(tail[-1]/tail[0], 25.+.5*100.*10./121.)

        # Cool the mixture to the parent enthalpy and turn off feeding.
        heat = tail[-1]-2.5*tail[0]
        c = new.cold.at[1, 0, 2].add(-heat).at[1, 0, -1].add(-heat)
        model = replace(model, clouds=replace(model.clouds, f_turb=0.))
        end, b, _, _ = stripped.transfer(g, model, new._replace(cold=c), .001)
        self.assertGreater(b.returned[0, 0], 0.)
        self.assertGreater(end.cold[0, 0, 5], 0.)
        assert_allclose(end.cold[..., :4].sum(0), c[..., :4].sum(0))
        assert_allclose(end.material+end.cold[..., 5:7].sum(0), [[1., 1.]])

    def test_smooth_peeling_is_second_order(self):
        # Constant pressure and slip, fixed count. dM/dt ∝ -M^(2/3).
        size = Sizes([1., .1], [1., 0.])
        model = rh.Medium(clouds=Clouds(0., 0., size, 1., f_mix=1., f_cool=0.),
                          stripped=rh.StrippedGas(recovery=0., dispersal=0.))
        g = SimpleNamespace(volume=jnp.ones(1), phi=jnp.zeros(1))
        hot = jnp.array([[1., 10., 200., 1.]])
        c = jnp.array([[[1., 0., 2.5, 0., 1., 2.5]], [[0.]*6]])
        state = stripped.State(hot, jnp.zeros((1, 0)), c, jnp.zeros((1, 2)), None)
        radius = (3./(4.*np.pi*100.))**(1./3.)
        end = .25*10.*radius/(10.*model.clouds.f_turb)

        @jax.jit
        def error(n):
            def step(_, now):
                return stripped.transfer(g, model, now, end/n)[0]
            s = jax.lax.fori_loop(0, n, step, state)
            return s.cold[0, 0, 0]-.75**3

        self.assertGreater(error(16)/error(32), 3.9)
        self.assertLess(abs(error(64)), 2.e-5)

    def test_last_piece_keeps_its_momentum_and_support(self):
        size = Sizes([10., .05], [1., 0.])
        model = rh.Medium(clouds=Clouds(0., 0., size, 1., f_turb=0.),
                          internal=rh.CloudTurbulence(), stripped=rh.StrippedGas())
        g = SimpleNamespace(volume=jnp.ones(1), phi=jnp.zeros(1))
        U = jnp.array([[1., 0., 150., 1.]])
        # Parent at its cutoff. No ablation, growth or other clouds.
        C = jnp.array([[[.1, 10., 500.25, 0., 1., .25]], [[0.]*6]])
        K = jnp.array([[[.02]], [[0.]]])
        state = stripped.State(U, jnp.zeros((1, 0)), C, jnp.zeros((1, 2)), K)
        end, b, _, _ = stripped.transfer(g, model, state, .1)
        assert_array_equal(end.hot, U)
        assert_array_equal(end.cold[0], 0.)
        assert_allclose(end.cold[1], C[0].at[:, 4].set(2.))
        assert_allclose(end.cloud_K, K[::-1])
        assert_allclose(b.extinct, 1.)
        assert_allclose(b.terminal, .1)
        assert_allclose(b.stripped, .1)
        assert_allclose(b.born, 2.)
        heating = jnp.array([[1., 2., 0.]])
        assert_array_equal(multifluid.deposit_heat(heating, end.cold, model), [[1., 0., 2.]])
        assert_array_equal(multifluid.deposit_heat(heating, 0.*C, model), [[3., 0., 0.]])

    def test_escaping_gas_limits_the_step_by_its_kinetic_energy(self):
        size = Sizes([1., .1], [1., 0.])
        model = rh.Medium(clouds=Clouds(0., 0., size, 1.),
                          stripped=rh.StrippedGas())
        g = SimpleNamespace(volume=jnp.ones(1), phi=jnp.zeros(1))
        U = jnp.array([[1., 0., 1.5, 1.]])
        # An orphan at speed 100 carries far more kinetic energy than the gas.
        C = jnp.array([[[0.]*6], [[.1, 10., 500.0025, 0., 1., .0025]]])
        state = stripped.State(U, jnp.zeros((1, 0)), C, jnp.zeros((1, 2)), None)
        trial, (b, _), peak = stripped._stage(g, model, state, 1.e-4, None)
        self.assertGreater(peak, 1.)
        self.assertLess(b.dispersed.item(), 1.e-3)
        assert_allclose(trial.hot[0, 2], 1.5*U[0, 2], rtol=1.e-12)

    def test_grain_and_element_budgets_in_two_pairs(self):
        net = plasma()
        mix = dust.mixture(net, sizes=2)
        clouds = Clouds(0., 0., Sizes([1.e29, 3.e29, 1.e28, 2.e28], [.5, .5, 0., 0.]), 8.e11)
        gas = rh.Medium(clouds=clouds, layers=2, dust=mix, ambient_dust=.2,
                        stripped=rh.StrippedGas())
        wind = rh.Wind([0., 1.e18, 3.e18], 1.e18, net, medium=gas)
        seed = rh.CloudSeed(1.e-25, 1.e6, temperature=[[1.e3], [1.e3], [1.e3], [1.e4]])
        start = wind.initial(.1, 1.e6, 1.e7, ions=(net.electrons == 0.), clouds=seed)
        p, opt, g = wind.inputs, wind.options, wind.grid(start)
        U, ions, extra, loss, peak, _ = interface.exchange(
            p, opt, g, start.U, start.ions, start.medium, 0., 1.e8)
        end = start._replace(U=U, ions=ions, medium=extra)
        q = wind.transfers(end)
        self.assertLess(peak, 1.)
        self.assertEqual(loss, 0.)
        self.assertTrue(np.all(q['dust_received'] > 0.))
        self.assertGreater(q['parcel_returned'][0], 0.)
        self.assertGreater(q['parcel_dispersed'][1], 0.)
        assert_allclose(wind.residuals(end)['dust_mass']/q['dust_initial'], 0., atol=2.e-13)
        z = wind.phases(end)
        assert_allclose(z['elements']/z['mass'][..., None], 1., rtol=2.e-13)
