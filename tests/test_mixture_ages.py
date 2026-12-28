"""Distinguish the age at stripping from the composition at birth."""

from collections import namedtuple
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from dust_inputs import plasma
from rincewind import dust, radhydro as rh
from rincewind.cascade import Cascade
from rincewind.clouds import Clouds, Sizes
from rincewind.geometry import Flared
from rincewind.physics import GAMMA
from rincewind.radhydro import occupied, stripped
from rincewind.radhydro.stripped import State, _age


class MixtureAges(unittest.TestCase):
    def test_order(self):
        law = rh.StrippedGas(ratios=rh.MixingRatios((.4, .6), (.2, .8)),
                             residence=(2., 5.))
        order = law.groups
        self.assertEqual(order.parents(14), 2)
        x = jnp.array([1., 2.])
        assert_allclose(order.share(x), [.4, .8, .6, 1.2]+[0.]*8)
        assert_allclose(order.collect(order.share(x)), x)
        with self.assertRaisesRegex(ValueError, "unforced"):
            order.parents(8)
        for invalid in ((0.,), (np.inf,), (-2.,)):
            with self.assertRaisesRegex(ValueError, "residence"):
                rh.StrippedGas(residence=invalid)

    def test_aging_two_opposing_streams(self):
        law = rh.StrippedGas(residence=(3.,))
        model = SimpleNamespace(stripped=law, layers=(1.,))
        C = jnp.array([[1., 0., 1., .7, 2., 3., GAMMA],
                       [1., 1., 1.5, .4, 4., 2., GAMMA],
                       [1., -1., 1.5, .8, 3., 1., GAMMA]])[:, None, :]
        K = jnp.full((3, 1, 1), .3)
        s = _age(None, model, State(None, None, C, None, K, 2.*K), 3.)
        assert_allclose(s.cold[0], C[0])
        assert_allclose(s.cold[1], C[1]*np.exp(-1.))
        assert_allclose(s.cold[..., :-1].sum(0), C[..., :-1].sum(0))
        assert_allclose(s.cloud_K.sum(0), K.sum(0))
        assert_allclose(s.cloud_V.sum(0), 2.*K.sum(0))
        m, p, E = s.cold[2, 0, :3]
        assert_allclose(s.cold[2, 0, -1]/GAMMA, E-.5*p*p/m)

    def test_restart_when_old_and_young_gas_coexist(self):
        R = 1.e18
        clouds = Clouds(0., 0., Sizes([1.e29, 1.e28, 1.e28], [1., 0., 0.]), 8.e11)
        mixing = rh.StrippedGas(surface=rh.SurfaceFeed(), support=.2, stirring=.3,
                                residence=(5.e6,))
        net = plasma()
        motion = Cascade(.1, R/2., mixing=.15, separate_wakes=True, flux_memory=True)
        medium = rh.Medium(clouds=clouds, layers=2, stripped=mixing, turbulence=motion,
                           internal=rh.CloudTurbulence(2.e5), stress=rh.WakeStress(.8, 4.),
                           dust=dust.mixture(net, sizes=2), ambient_dust=.1)
        wind = rh.Wind(np.linspace(0., 2.*R, 5), R, net, medium=medium, photons=1.e41,
                       self_light=True, tube=8, geometry=Flared(R, 5.*R, omega=np.pi))
        seed = rh.CloudSeed([[1.e-25], [0.], [0.]], velocity=1.e6, temperature=1.e3)
        start = wind.initial(.1, 1.e6, 5.e7, ions=(net.electrons == 0.),
                             eddies=(3.e6, .1*R), clouds=seed)
        end = wind.advance(start, 1.e7)
        x = rh.stripped_rates(wind, end)
        assert_allclose(x["stripped"][1], 0.)
        assert_allclose(x["aging"][1], 0.)
        self.assertTrue(np.all(x["aging"][0] > 0.))
        self.assertTrue(np.all(end.medium.cold[2, :, 0] > 0.))
        budget = wind.residuals(end)
        for i, k in enumerate(("mass", "momentum", "energy")):
            assert_allclose(budget[k]/start.initial[i], 0., atol=1.e-10)
        assert_allclose(budget["photons"]/end.photons.sum(), 0., atol=1.e-10)
        solids = wind.transfers(end)["dust_initial"]
        assert_allclose(budget["dust_mass"]/solids, 0., atol=1.e-10)
        empty = wind.initial(.1, 1.e6, 5.e7, ions=(net.electrons == 0.),
                             eddies=(3.e6, .1*R))
        still_empty = wind.advance(empty, 1.e7)
        self.assertLess(int(still_empty.steps), int(end.steps))
        assert_allclose(still_empty.medium.cold[..., 0], 0.)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"gust.npz"
            wind.save(end, path)
            a = wind.advance(end, 2.e7)
            b = wind.advance(wind.resume(path), 2.e7)
            for p, q in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
                np.testing.assert_array_equal(p, q)

    def test_two_finite_age_bins(self):
        law = rh.StrippedGas(residence=(1., 1.))
        model = SimpleNamespace(stripped=law, layers=(1.,))
        # A single cohort starts the clock with unit mass. The two
        # fractions yet to reach the last bin are exp(-t) and t exp(-t).
        packet = jnp.array([1., .75, 1.+.5*.75**2, .4, 4., 2., GAMMA])
        C = jnp.zeros((4, 1, len(packet))).at[1, 0].set(packet)
        V = C[..., :1]
        initial = State(None, None, C, None, .3*V, V)

        @jax.jit
        def step(x, dt):
            a = _age(None, model, x, .5*dt)
            return _age(None, model, a, .5*dt, reverse=True)

        def error(n):
            x = initial
            for _ in range(n):
                x = step(x, 1./n)
            assert_allclose(x.cold.sum(0)[0], packet)
            assert_allclose(x.cold[1, 0, 0], np.exp(-1.))
            return abs(x.cold[2, 0, 0]-np.exp(-1.))

        self.assertLess(error(12), .26*error(6))

    def test_confined_merger_preserves_wind_entropy(self):
        clouds = Clouds(0., 0., Sizes([1.]*3, [1., 0., 0.]), 1., f_mix=0., f_cool=0.)
        law = rh.StrippedGas(residence=(1.,), recovery=0., dispersal=0.)
        model = rh.Medium(clouds=clouds, stripped=law, displacement=rh.Displacement(1.))
        g = namedtuple("Grid", "phi volume")(0., jnp.ones(1))
        # Ten percent of the volume in two dense streams at equal pressure.
        H = GAMMA*.1
        U = jnp.array([[.9, 0., 1.-H, 0.]])
        C = jnp.array([[0.]*7, [50., 100., 100.+.5*H, .4, 1., 1., .5*H],
                       [50., 0., .5*H, .2, 1., 1., .5*H]])[:, None, :]
        x = State(U, jnp.zeros((1, 1)), C, jnp.zeros((1, 2)), None, None)
        initial = occupied.common_energy(g, U, C)
        x, _, _, peak = jax.jit(lambda x: stripped.transfer(g, model, x, .1))(x)
        ratio = occupied.common_energy(g, x.hot, x.cold)/initial
        self.assertGreater(peak, 1.)
        assert_allclose(peak, ratio-1.)
        z, _ = occupied.factors(ratio)
        layer = x.cold[..., -1].sum(0)
        assert_allclose(layer, occupied.enthalpy(g, x.cold).sum(0))
        filling = z*layer/(GAMMA*initial*ratio)
        assert_allclose(filling, 1.-.9*ratio**(-1./GAMMA), rtol=1.e-12)
        assert_allclose(x.hot[:, 2]+x.cold[..., 2].sum(0), U[:, 2]+C[..., 2].sum(0))
