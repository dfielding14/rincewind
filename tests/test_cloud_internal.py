"""Conservative internal cloud support, pressure work and energy transfers."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind import cloud_internal as kinetic, cloud_sources
from rincewind import radhydro as rh
from rincewind.cascade import Cascade
from rincewind.clouds import Clouds, Exchange, Sizes, local
from rincewind.feedback import Wake
from rincewind.physics import GAMMA
from rincewind.radhydro import matter, reactions


class InternalTests(unittest.TestCase):
    def test_stirring_by_captured_gas(self):
        model = rh.CloudTurbulence(capture=.6)
        state = SimpleNamespace(temperature_ratio=100., temperature=1./GAMMA)
        book = SimpleNamespace(grow=2., hstar=jnp.array([0., 1.e-5, -1.e6, 40.]),
                               cstar=0., dropout=2., partial=1.,
                               radiation=jnp.array([11., 11., 11., 4.]))
        # No heating at zero slip, a quadratic at low Mach number, a
        # sonic cap for large slip and no use of dropout or partial losses.
        assert_allclose(model.incident(state, book), [0., .6e-10/11., 6., 1.], rtol=2.e-10)
        with self.assertRaises(ValueError):
            rh.CloudTurbulence(capture=1.01)

    def test_capture_divides_its_budget_with_skin_and_light(self):
        from rincewind.cloud_laws import CloudTail
        from rincewind.radhydro import interface

        net = rh.hydrogen([13.6, 55., 500.])
        net.bands[:] = net.power[..., None]*np.array([.3, .1])/net.photon
        clouds = Clouds(0., 0., 1.e28, 8.e11, law=CloudTail(cooling_fraction=.98))
        budgets = []
        dt = 1.e7
        for efficiency in (0., 1.):
            model = rh.Medium(clouds=clouds, layers=2, skin_heat=.7, exchange_depth=.25,
                              internal=rh.CloudTurbulence(drag=0., capture=efficiency),
                              slip_heat=1., implicit=True, interface_light="path")
            w = rh.Wind([0., 1.e18, 2.e18], 1.e18, net, medium=model)
            s = w.initial(1., 1.e6, 1.e7, ions=[0., 1.], clouds=rh.CloudSeed(1.e-25))
            step = jax.jit(interface.exchange, static_argnames="opt")
            _, _, m, radiated, _, heat = step(w.inputs, w.options, w.grid(s), s.U,
                                               s.ions, s.medium, 0., dt)
            gain = w.transfers(s._replace(medium=m))["internal_capture"]
            assert_allclose(m.interface.sum(0)*dt*net.photon/radiated, [.3, .1])
            budgets.append([gain, radiated, heat.sum()])
        base, active = np.asarray(budgets)
        self.assertEqual(base[0], 0.)
        self.assertGreater(active[0], 0.)
        assert_allclose((base[1:]-active[1:])/active[0], [.3, .7])
        end = w.advance(s, 2.*dt)
        res = w.residuals(end)
        self.assertGreater(w.transfers(end)["internal_capture"], 0.)
        assert_allclose(res["energy"]/end.initial[2], 0., atol=1.e-12)
        assert_allclose(res["internal_energy"]/end.medium.cloud_K.sum(), 0., atol=1.e-12)

    def test_thermal_floor_and_adiabat(self):
        thermal = jnp.geomspace(1.e-9, 1.e8, 71)[:, None]
        bound = jnp.geomspace(1.e-9, 1.e8, 61)
        H = jax.jit(kinetic.equilibrium)(thermal, bound)
        assert_allclose(thermal/H+(bound/H)**GAMMA, 1., rtol=2.e-14)
        K = 2.e47
        H0 = 3.7*K
        H1 = kinetic.equilibrium(.1*K, kinetic.lower(K, H0))
        K1 = kinetic.compressed(K, H0, H1)
        self.assertGreater(K1, K)
        assert_allclose(H1-GAMMA*K1, .1*K, rtol=1.e-13)
        assert_allclose(kinetic.compressed(K1, H1, H0), K, rtol=1.e-14)
        K2 = kinetic.stirred(K, H0, 2*H0)
        assert_allclose(3*H0-GAMMA*K2, (H0-GAMMA*K)*3**(1-GAMMA))
        assert_array_equal(kinetic.equilibrium(thermal, 0.), thermal)

    def test_finite_energy_supply_and_decay(self):
        model = rh.CloudTurbulence(drag=.25)
        assert_allclose(model.drive(jnp.array([100., 1., 1., 1.]),
                                    jnp.array([11., 8., 3., -5.]),
                                    jnp.array([3., 6., .2, 1.])), [1., 2., .2, 0.])
        # A one-crossing interval leaves 4/9 of the initial K.
        K, m, R = 2.e48, 1.e36, 7.e18
        dt = R/np.sqrt(2*K/m)
        assert_allclose(model.heat(K, m, R, dt)/K, 5/9)
        assert_allclose(model.heat(K, m, R, 1.e-12*dt)/K, 1.e-12, rtol=1.e-10)
        assert_allclose(model.heat(K, m, R, 1.e12*dt)/K, 1.)
        for kw in [dict(drag=1.5), dict(dispersion=(1., -1.)), dict(decay=np.inf)]:
            with self.assertRaises(ValueError):
                rh.CloudTurbulence(**kw)

    def test_cold_pressure_changes_geometry_and_preserves_thermal_gate(self):
        model = Clouds(0., 0., 1., 1.)
        gas = jnp.array([[1., 2., 2.]])
        C = jnp.array([[[1., 0., 2.5, 0., 1.]]])
        base = local(gas, C, model, None)
        large = local(gas, C, model, None, cloud_K=jnp.array([[[6.]]]))
        assert_array_equal(large.active, True)
        assert_allclose(large.cold_pressure, .4)
        assert_allclose(large.radius/base.radius, 5.**(1./3.))
        assert_allclose(large.drag/base.drag, 5.**(2./3.))

    def test_balanced_skin_transfer(self):
        m = jnp.array([1.])
        K = jnp.array([[2., 4.]])
        G = jnp.array([.01])
        after = kinetic.retained(K, m, G, G, (.98, .02))
        assert_allclose(after, [[2., 4*np.exp(-.5)]], rtol=2.e-14)
        for skin in (None, (.98, .02)):
            captured = kinetic.retained(K, m, G, 0.*G, skin)
            assert_allclose(captured.sum(), K.sum())
            stripped = kinetic.retained(K, m, 0.*G, G, skin)
            self.assertLess(stripped.sum(), K.sum())
        assert_allclose(kinetic.retained(K, m, 0.*G, G, None), .99*K)

    def test_energy_with_irradiation_and_hot_wake(self):
        R = 3.e18
        model = rh.Medium(clouds=Clouds(1e18, 2e6, Sizes((1e29, 1e30), (.1, .9)), 8e11),
                          layers=2, exchange_depth=.15, skin_heat=.01, cloud_floor=100., implicit=True,
                          turbulence=Cascade(.1, R/10, separate_wakes=True), wake=Wake(),
                          internal=rh.CloudTurbulence((3.e5, 1.e6)))
        w = rh.Wind(np.linspace(0., 2*R, 7), R, rh.hydrogen(), medium=model,
                    mass=1.e19, power=1.e34, photons=1.e41, self_light=True)
        s = w.initial(.1, 1.e6, 2.e7, ions=[0., 1.], clouds=rh.CloudSeed(1.e-25,
                      velocity=.5e7, temperature=1.e3))
        assert_allclose(w.phases(s)['temperature'][:, 1:], 1.e3, rtol=1.e-12)
        assert_allclose(w.phases(s)['cloud_dispersion'][0], [3.e5, 3.e5, 1.e6, 1.e6])
        checks = rh.cloud_checks(w, s)
        sigma = np.array([3.e5, 1.e6])[:, None]
        assert_allclose(checks["decay_time"], w.phases(s)["cloud_radius"]/(np.sqrt(3.)*sigma))
        self.assertTrue(np.all(checks["thermal_virial_ratio"] < checks["virial_ratio"]))
        self.assertTrue(np.all(checks["sound_time"] > 0.))
        end = w.advance(s, 1.e10)
        ledger = w.transfers(end)
        for field in ('seed', 'launch', 'drive', 'export', 'decay', 'shed'):
            self.assertGreater(ledger['internal_'+field], 0.)
        res = w.residuals(end)
        for key in ('internal_energy', 'turbulent_energy', 'energy'):
            assert_allclose(res[key]/ledger['internal_seed'], 0., atol=2.e-11)
        assert_allclose(res['mass']/end.initial[0], 0., atol=2.e-13)
        assert_allclose(res['photons']/(1.+end.photons.sum(0)), 0., atol=2.e-12)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'state.npz'
            w.save(end, path)
            restored = w.resume(path)
            assert_array_equal(restored.medium.cloud_K, end.medium.cloud_K)

    def test_shed_heat_prevents_a_premature_temperature_stop(self):
        def law(s, model, table):
            return Exchange(grow=.1, loss=.05)
        m = Clouds(0., 0., .2, 1., law=law)
        U = jnp.array([[1., 0., 1.001/(GAMMA-1), 0.]])
        C = jnp.array([[[.2, 0., .5, 0., 1.]]])
        K = jnp.array([[[.4]]])
        def update(k):
            return cloud_sources.exchange_cells(U, C, jnp.ones(1), jnp.zeros(1), .1, m,
                         temperature=jnp.ones((1, 1)), cloud_K=k)
        with self.assertRaisesRegex(ValueError, "per stream"):
            update(K[..., 0])
        cold = update(None)
        hot, after, book, _ = jax.jit(update)(K)
        self.assertLess(cold[2].grow[0, 0], .005)
        assert_allclose(book.grow, .01)
        assert_allclose(book.loss, .005)
        expected = .4/1.025
        assert_allclose(book.cloud_K, expected, rtol=1.e-13)
        self.assertGreater(hot[0, 2]/hot[0, 0], U[0, 2])
        initial = (U[0, 2]+C[0, 0, 2])+GAMMA*K.sum()
        final = (hot[0, 2]+after[0, 0, 2])+GAMMA*book.cloud_K.sum()+book.radiation.sum()
        assert_allclose(final, initial, rtol=1.e-13)

    def test_driven_decay_converges_quadratically(self):
        model = rh.CloudTurbulence()
        @jax.jit
        def integrate(n):
            def advance(i, k):
                H = 3.+.8*i/n
                radius = (H/3.)**(1/3)
                h = jnp.array([H])
                drive = jnp.ones_like(k)*(.8/n)
                return kinetic.advance(model, k, h, drive, 1., radius, 1./n)[0]
            return jax.lax.fori_loop(0, n, advance, jnp.array([.2]))[0]
        coarse, mid, fine = [integrate(n) for n in (16, 32, 64)]
        assert_allclose((coarse-mid)/(mid-fine), 4., rtol=.015)

    def test_implicit_compression_under_external_cooling(self):
        rates = dict(Z=[1], abundance=[1.], atomic_weight=[1.], logT=[1., 9.],
                     impact=np.zeros((2, 2)), sigma=[[0.], [0.]],
                     threshold=[13.6, 0.], energy=[20.], recombination=np.zeros((2, 2)))
        net = rh.plasma(rates, np.zeros((2, 2, 2)))
        model = rh.Medium(clouds=Clouds(0., 0., 1.e28, 1.e12), implicit=True,
                          cloud_floor=50., internal=rh.CloudTurbulence(1.e6))
        wind = rh.Wind([0., 1.e18, 2.e18], 1.e18, net, medium=model, self_light=False)
        s = wind.initial(.1, 1.e6, ions=[0., 1.], clouds=rh.CloudSeed(1.e-25, temperature=300.))
        p, g = wind.inputs, wind.inputs.grid
        a = matter.phases(g, s.U, s.ions, s.medium, model.layers)
        heat = jnp.zeros_like(a.heat).at[:, 1].set(-.9*a.heat[:, 1])
        react = jax.jit(reactions.apply, static_argnames='opt')
        u, ions, extra, _, _, _, cost, error, _, ok = react(
            p, wind.options, g, p.chords, s.U, s.ions, s.medium, 1.e7, p.history[1][0, 2:],
            s.flux, None, heating=heat)
        self.assertTrue(ok)
        self.assertLessEqual(error, wind.options.field_tol)
        self.assertGreater(cost, 0.)
        after = wind.phases(s._replace(U=u, ions=ions, medium=extra))
        assert_allclose(after['temperature'][:, 1], 50., rtol=2.e-10)
        scale = (after['density'][:, 1]/a.density[:, 1])**(GAMMA-1.)
        assert_allclose(extra.cloud_K[0, :, 0], s.medium.cloud_K[0, :, 0]*scale)
        change = (extra.cold[..., 2]-s.medium.cold[..., 2]).sum()
        assert_allclose(change, heat.sum()+cost, rtol=2.e-12)
