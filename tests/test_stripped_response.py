"""Detached gas carries its donor volume through fixed-pressure exchange."""

from dataclasses import replace
from types import SimpleNamespace
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind import radhydro as rh
from rincewind.cascade import Cascade
from rincewind.clouds import Clouds, Sizes
from rincewind.physics import GAMMA
from rincewind.radhydro import buoyancy, interface, matter, response, stripped


class StrippedResponseTests(unittest.TestCase):
    def setUp(self):
        clouds = Clouds(0., 0., Sizes((1., .1), (1., 0.)), 1.)
        self.model = rh.Medium(clouds=clouds, layers=(.7, .3), response=1./3.,
                               turbulence=Cascade(), internal=rh.CloudTurbulence(),
                               stripped=rh.StrippedGas(support=.4, stirring=.1))
        self.g = SimpleNamespace(volume=jnp.ones(1), phi=jnp.array([-2.]))
        # P_hot = 100. Both cloud streams start below that pressure.
        hot = jnp.array([[1., 10., 198., 1.]])
        V = jnp.array([[[.004, .006]], [[.002, .001]]])
        K = jnp.array([[[.1, .05]], [[.03, .01]]])
        C = jnp.array([[[1., 0., -.5, 0., 1., GAMMA*.2, GAMMA*.3]],
                       [[.2, .2, .25, 0., 2., GAMMA*.1, GAMMA*.15]]])
        self.state = stripped.State(hot, jnp.zeros((1, 0)), C, jnp.array([[30., 6.]]), K, V)

    def check_budget(self, old, new, pressure):
        assert_allclose(new.hot+new.cold[..., :4].sum(0),
                        old.hot+old.cold[..., :4].sum(0), rtol=2.e-13)
        energy = new.cold[..., 5:]/GAMMA
        assert_allclose(matter.enthalpy(self.g, new.cold),
                        energy.sum(-1)+pressure*new.cloud_V.sum(-1), rtol=2.e-13)
        self.assertTrue(np.all(energy >= new.cloud_K))

    def test_label_new_gas_by_its_thermal_energy(self):
        # The parents mix at fixed total volume. Their thermal energies
        # exclude 30 (wind) and 0.15 (cloud) in random motions.
        law = replace(self.model.stripped, sampling=rh.EnthalpySampling(1., 20.))
        model = replace(self.model, stripped=law)
        def requested(state, medium):
            _, _, d = stripped._rates(
                self.g, medium, state, jnp.array([150.*GAMMA]), details=True)
            return 20.*np.exp(d)
        # H/C = 0.1. Half the loss of bulk kinetic energy becomes heat.
        assert_allclose(requested(self.state, model), .1*GAMMA*(120.-.35+25.))
        # With no random motions in the recipients, the wind's eddies
        # become heat too. Only the 10% sent to the wind wake is retained.
        model = replace(model, internal=None, stripped=replace(law, support=0.))
        assert_allclose(requested(self.state._replace(cloud_K=None), model),
                        .1*GAMMA*(150.-.5+45.))

    def test_birth_heats_at_fixed_volume(self):
        s = self.state
        s = s._replace(cold=s.cold.at[1].set(0.), cloud_V=s.cloud_V.at[1].set(0.),
                       cloud_K=s.cloud_K.at[1].set(0.))
        new, (book, _), peak = stripped._stage(self.g, self.model, s, .001, None)
        self.assertLess(peak, .5)
        cold, hot = book.stripped.item(), book.entrained.item()
        assert_allclose(cold/hot, 10.)  # sqrt(actual density contrast)
        weight = np.array(self.model.layers)
        slip = .5*cold*hot/(cold+hot)*10.**2
        assert_allclose(new.cloud_V[0], (1.-cold)*s.cloud_V[0])
        assert_allclose(new.cloud_V[1], cold*s.cloud_V[0]+hot*weight)
        assert_allclose(new.cold[1, :, 5:]/GAMMA,
                        cold*s.cold[0, :, 5:]/GAMMA+(150.*hot+.9*slip)*weight)
        assert_allclose(book.dropout, GAMMA*30.*hot)
        assert_allclose(new.cloud_K[1], cold*s.cloud_K[0]+(30.*hot+.4*slip)*weight)
        self.check_budget(s, new, 100.)

    def test_return_and_escape_through_two_stages(self):
        s = self.state
        _, _, back, _, radius = stripped._rates(self.g, self.model, s, 250.)
        close = (3.-(2.75+.5)/1.5)/2.
        assert_allclose(back, close*.2*np.sqrt(GAMMA*(GAMMA-1.)*.5)/radius)
        run = jax.jit(lambda state: stripped.transfer(self.g, self.model, state, .002))
        new, book, _, peak = run(s)
        self.assertLess(peak, .5)
        self.assertGreater(book.returned.item(), 0.)
        self.assertGreater(book.dispersed.item(), 0.)
        assert_allclose(new.cloud_K.sum()-s.cloud_K.sum(),
                        (book.internal_drive-book.internal_shed).sum())
        self.check_budget(s, new, 100.)
        # Exterior work is paid once after the exchange and its average.
        U, C = response.work(self.g, new.hot, new.cold, new.cloud_V, self.model.layers)
        P = buoyancy.pressure(self.g, U)
        self.assertGreater(abs(P.item()-100.), .01)
        self.check_budget(s, new._replace(hot=U, cold=C), P)

    def test_last_piece_carries_both_layers(self):
        s = self.state._replace(cold=self.state.cold.at[0, 0, 4].set(101.))
        model = replace(self.model, clouds=replace(self.model.clouds, f_turb=0.),
                        stripped=rh.StrippedGas(recovery=0., dispersal=0.))
        new, book, _, _ = stripped.transfer(self.g, model, s, .001)
        assert_allclose(book.terminal, 1.)
        for a in (new.cold, new.cloud_K, new.cloud_V):
            assert_array_equal(a[0], 0.)
        assert_allclose(new.cloud_V[1], s.cloud_V.sum(0))
        assert_allclose(new.cloud_K[1], s.cloud_K.sum(0))
        lost_motion = .5*.2/1.2
        assert_allclose(new.cold[1, :, 5:], s.cold[..., 5:].sum(0)
                        +GAMMA*lost_motion*np.array(model.layers))
        self.check_budget(s, new, 100.)

    def test_detached_wind_without_internal_support(self):
        sizes = Sizes((1.e30, 1.e28), (1., 0.))
        model = rh.Medium(clouds=Clouds(0., 0., sizes, 8.e10, c_drag=0.),
                          stripped=rh.StrippedGas(), layers=2, response=1./3.)
        w = rh.Wind([0., 1.e18, 2.e18], 1.e18, rh.hydrogen(), medium=model)
        seed = rh.CloudSeed([[1.e-25], [0.]], temperature=1.e3, pressure_ratio=.2)
        s = w.initial(.1, 1.e6, 1.e7, ions=[0., 1.], clouds=seed)
        g = w.inputs.grid
        run = jax.jit(interface.exchange, static_argnames="opt")
        U, ions, extra, loss, peak, _ = run(w.inputs, w.options, g, s.U, s.ions, s.medium, 0., 1.e8)
        self.assertLess(peak, 1.)
        self.assertEqual(loss, 0.)
        self.assertTrue(np.all(extra.cloud_V[1] > 0.))
        layer = matter.layers(extra.cold[..., 5:], model.layers)
        stored = (layer[..., -1]/GAMMA + buoyancy.pressure(g, U)[:, None]*extra.cloud_V).sum(-1)
        assert_allclose(matter.enthalpy(g, extra.cold), stored, rtol=1.e-12)
        assert_allclose(U+extra.cold[..., :4].sum(0),
                        s.U+s.medium.cold[..., :4].sum(0), rtol=2.e-13)
        start = matter.layers(s.medium.cold[..., 5:], model.layers)
        assert_allclose(ions+layer[..., :-1].sum((0, 2)), s.ions+start[..., :-1].sum((0, 2)))
