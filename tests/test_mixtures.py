"""Multiple independently evolving mixtures from each cloud population."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from dust_inputs import plasma
from rincewind import cascade, dust, radhydro as rh
from rincewind.cascade import Cascade
from rincewind.clouds import Clouds, Sizes
from rincewind.geometry import Flared
from rincewind.physics import GAMMA
from rincewind.radhydro import buoyancy, matter, multifluid, response, stripped


class MixtureTests(unittest.TestCase):
    def setUp(self):
        self.split = rh.MixingRatios((.5, .5), (.05, .95))
        size = Sizes((1., 2., .1, .2, .3, .4), (.5, .5, 0., 0., 0., 0.))
        clouds = Clouds(0., 0., size, 1.)
        self.law = rh.StrippedGas(support=.4, stirring=.1, breakup=2., ratios=self.split)
        self.model = rh.Medium(clouds=clouds, stripped=self.law, turbulence=Cascade(),
                               internal=rh.CloudTurbulence())
        self.grid = SimpleNamespace(volume=jnp.ones(1), phi=jnp.zeros(1))
        hot = jnp.array([[1., 10., 200., 1.]])
        # Distinct tags on two parents. The second moves with the wind.
        c = jnp.array([[1., 0., 2.5, 0., 1., 1., 2.5],
                       [2., 20., 105., 0., 1., 0., 5.]] + [[0.]*7]*4)[:, None, :]
        self.state = stripped.State(hot, jnp.zeros((1, 1)), c, jnp.zeros((1, 2)),
                                    jnp.zeros_like(c[..., :1]))

    def test_quadrature_and_layout(self):
        for sigma in (0., 1.3, 2.):
            p = rh.MixingRatios.lognormal(sigma, 8)
            assert_allclose(sum(p.hot), 1.)
            assert_allclose(p.hot, p.cold[::-1])
            self.assertTrue(np.all(np.diff(np.array(p.hot)/p.cold) >= 0.))
        for c, h in [([], []), ([0., 1.], [0., 1.]), ([1.], [.5, .5]), ([.7, .4], [.8, .2])]:
            with self.assertRaises(ValueError):
                rh.MixingRatios(c, h)
        with self.assertRaises(ValueError):
            self.split.parents(5)
        x = self.state.cold[:2]
        assert_allclose(self.split.collect(self.split.share(x)), x)

    def budget(self, old, new):
        def total(s):
            return s.hot + s.cold[..., :4].sum(0)
        assert_allclose(total(new), total(old), rtol=1.e-13)
        assert_allclose(new.material + new.cold[..., 5:6].sum(0),
                        old.material + old.cold[..., 5:6].sum(0), rtol=1.e-13)

    def test_birth_retains_macroscopic_variance(self):
        end, (b, _), _ = stripped._stage(self.grid, self.model, self.state, .001, None)
        self.budget(self.state, end)
        m, p = np.asarray(end.cold[[2, 4], 0, :2]).T
        c, h = float(b.stripped.sum()), float(b.entrained.sum())
        assert_allclose(m, c*np.array(self.split.cold) + h*np.array(self.split.hot))
        assert_allclose(p, 10.*h*np.array(self.split.hot))
        assert_allclose(end.cold[1], self.state.cold[1])
        assert_allclose(end.cold[3::2], 0.)
        # Slip energy remaining in resolved motion cannot also heat the gas.
        variance = .5*np.sum(m*(p/m-p.sum()/m.sum())**2)
        self.assertGreater(variance, 0.)
        assert_allclose(b.slip_energy.sum()+variance, .5*c*h/(c+h)*10.**2)
        assert_allclose(end.cold[0, 0, 4], 1.+2.*c)

    def test_dilute_birth_carries_hot_material_and_support(self):
        # Same cloud, two occupation numbers. In the second shell, the
        # wind mass fraction and breakup count per second are below 1e-308.
        size = Sizes((1.e35, 3.e34, 3.e34), (1., 0., 0.))
        clouds = Clouds(0., 0., size, 1.e11, f_mix=.6, f_cool=.45)
        model = replace(self.model, clouds=clouds, turbulence=Cascade(separate_wakes=True))
        g = SimpleNamespace(volume=jnp.full(2, 6.e60), phi=jnp.zeros(2))
        hot = jnp.tile(1.e36*jnp.array([1., 1.e8, 6.5e15, 1.]), (2, 1))
        mass = jnp.array([1.e20, 1.e-265])
        core = mass[:, None]*jnp.array([1., 0., 2.5e11, 0., 1.e-35, 1., 2.5e11])
        C = jnp.zeros((3, 2, 7)).at[0].set(core)
        KL = cascade.inject(jnp.full(2, 1.e50), 1.e18, separate=True)
        V = response.volume(C, model.layers, buoyancy.pressure(g, hot))
        for volume in (None, V):
            model = replace(model, response=None if volume is None else 1./3.)
            state = stripped.State(hot, hot[:, :1], C, KL, jnp.zeros_like(V), volume)
            run = jax.jit(lambda s: stripped._stage(g, model, s, 1.e7, None))
            end, (book, _), peak = run(state)
            assert_allclose(end.cold[1:, :, 3], book.entrained, rtol=1.e-13)
            self.assertTrue(np.all(end.cold[1:, :, -1] > GAMMA*end.cloud_K[1:, :, 0]))
            for x in (end.cold, end.cloud_K, end.KL[None, :, 2:], book.splits, book.dropout,
                      end.cloud_V):
                if x is not None:
                    assert_allclose(x[:, 1]/mass[1], x[:, 0]/mass[0], rtol=1.e-13)
            trace = state._replace(cold=C.at[:, 0].set(0.),
                                   cloud_V=None if volume is None else V.at[:, 0].set(0.))
            assert_allclose(run(trace)[-1], peak, rtol=1.e-13)

    def test_return_of_dilute_mixture(self):
        # Both mixtures are cool enough to return at the same specific rate.
        c = self.state.cold
        many, few = 1.e34*c[0], 1.e-276*c[0]
        c = c.at[0].set(2.*many).at[2].set(many).at[4].set(few)
        state = self.state._replace(hot=1.e35*self.state.hot, cold=c)
        g = SimpleNamespace(volume=1.e35*self.grid.volume, phi=self.grid.phi)
        _, _, back, _, _ = stripped._rates(g, self.model, state, 250.)
        assert_allclose(back[2]/few[:, 0], back[0]/many[:, 0], rtol=1.e-13)
        moving = few.at[:, 1].set(2.*few[:, 0])
        assert_allclose(stripped._joined(moving, many), 2.*few[:, 0], rtol=1.e-13)

    def test_returns_heat_parent_at_fixed_volume(self):
        # Two cooled streams come back with opposite velocities. Their
        # mean momentum vanishes while both give kinetic energy to the gas.
        model = replace(self.model, response=1./3.,
                        clouds=replace(self.model.clouds, f_turb=0.))
        c = self.state.cold.at[2, 0].set(jnp.array([1., 1., 3., 1., 4., 0., 2.5]))
        c = c.at[4, 0].set(c[2, 0].at[1].set(-1.))
        s = self.state._replace(cold=c, cloud_V=.01*c[..., :1])
        end, (b, _), _ = stripped._stage(self.grid, model, s, .001, None)
        self.budget(s, end)
        mass, v = end.cold[0, 0, :2]
        self.assertGreater(mass, 1.)
        assert_allclose(v, 0., atol=1.e-15)
        assert_allclose(end.cold[0, 0, -1], 2.5*mass + .5*GAMMA*b.returned.sum())
        assert_allclose(matter.enthalpy(self.grid, end.cold),
                        end.cold[..., -1]/GAMMA+100.*end.cloud_V.sum(-1))

    def test_final_piece_and_reserved_launch_heat(self):
        c = self.state.cold.at[0, 0, 4].set(1.e4)
        s = self.state._replace(cold=c)
        end, b, _, _ = stripped.transfer(self.grid, self.model, s, 0.)
        self.budget(s, end)
        assert_allclose(end.cold[0], 0.)
        assert_allclose(end.cold[2:, 0, 0], [.5, 0., .5, 0.])
        assert_allclose(b.terminal.sum(), 1.)
        assert_allclose(b.extinct.sum(), 1.e4)
        heat = jnp.array([[0., 10., 20., 0., 0., 0., 0.]])
        assert_allclose(multifluid.deposit_heat(heat, end.cold, self.model),
                        [[0., 0., 20., 5., 0., 5., 0.]])

    def test_reacting_streams_in_one_lobe(self):
        net = plasma()
        R = 1.e18
        size = Sizes((1.e30, 3.e29, 3.e29), (1., 0., 0.))
        model = replace(self.model, clouds=Clouds(0., 0., size, 8.e11), implicit=True,
                        response=1./3., dust=dust.mixture(net, sizes=2), ambient_dust=.2,
                        turbulence=Cascade(.1, R/10, mixing=.3, separate_wakes=True,
                                           flux_memory=True))
        wind = rh.Wind(np.linspace(0., 2.*R, 5), R, net, medium=model,
                       geometry=Flared(R, 5.*R, omega=np.pi), tube=4,
                       photons=1.e39, self_light=True)
        seed = rh.CloudSeed([[1.e-25], [0.], [0.]], 1.e6, temperature=1.e3)
        start = wind.initial(.1, 1.e6, 1.e7, ions=(net.electrons == 0.), clouds=seed)
        end = wind.advance(start, 1.e8)
        b = wind.transfers(end)
        assert_allclose(b["parcel_entrained"]/b["parcel_entrained"].sum(), self.split.hot)
        self.assertTrue(np.all(end.medium.cold[..., 0].sum(1) > 0.))
        r = wind.residuals(end)
        for i, k in enumerate(("mass", "momentum", "energy")):
            assert_allclose(r[k]/start.initial[i], 0., atol=2.e-12)
        assert_allclose(r["dust_mass"]/b["dust_initial"], 0., atol=2.e-12)
        assert_allclose(r["photons"]/end.photons.sum(), 0., atol=2.e-12)
