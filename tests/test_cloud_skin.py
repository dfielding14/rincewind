"""Stirred surface exchange in mass coordinates and its thermal cutoff."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from rincewind import cloud_skin, cloud_sources
from rincewind.clouds import Clouds, Sizes, local
from rincewind.radhydro import Medium

CP = cloud_sources.CP


def state(f, hot, core):
    """One gram in each phase. Skin P/rho is one. Tag all cloud mass."""
    material = np.column_stack((f, np.array(f)*CP*core))
    material[-1, -1] = f[-1]*CP
    u = jnp.array(np.r_[1., 0., 1.5*hot, 0., np.zeros(material.size)][None])
    c = jnp.array(np.r_[1., 0., material[:, 1].sum(), 0., 1., material.ravel()][None, None])
    return u, c


class SkinTests(unittest.TestCase):
    def test_depth_controls_mass_at_every_resolution(self):
        clouds = Clouds(0., 0., 1., 1.)
        assert_allclose(Medium(clouds, layers=3).layers, [5/9, 3/9, 1/9])
        assert_allclose(Medium(clouds, layers=(7, 2, 1), exchange_depth=.1).layers,
                        [.7, .2, .1])
        for n in (2, 4, 8):
            f = Medium(clouds, layers=n, exchange_depth=.125).layers
            assert_allclose(f[-1], .125)
            u, c = state(f, hot=10., core=.25)

            def turn(i, rows):
                h, y = rows
                amount = jnp.full((1, 1), .5/128)
                dh, cold, _ = cloud_skin.exchange(f, h, y, amount, amount)
                return h.at[:, 4:].add(dh.sum(0)), y.at[..., 5:].set(cold)

            h, y = jax.lax.fori_loop(0, 128, turn, (u, c))
            # Equal mass rates leave the interior untouched. The
            # abundance difference decays at rate 1/Mh + 1/Mskin.
            exact = -np.expm1(-9*.5)/9
            assert_allclose(h[:, 4::2].sum(), exact, rtol=2.e-6)
            assert_allclose(y[..., 5:-2], c[..., 5:-2], rtol=1.e-13)
        for layers, depth in [(1, .1), ((.8, .2), .1), (3, 0.), (3, 1.1), (2, np.nan)]:
            with self.assertRaises(ValueError):
                Medium(clouds, layers=layers, exchange_depth=depth)
        with self.assertRaises(ValueError):
            Medium(layers=2, exchange_depth=.1)

    def test_geometry_and_condensation_stop(self):
        f = (.9, .1)
        model = Clouds(0., 0., 1., 1., law=lambda *a: (.005, 0., 0.))
        volume, phi = jnp.ones(1), jnp.zeros(1)

        @jax.jit
        def step(u, c):
            return cloud_sources.exchange_cells(u, c, volume, phi, 1., model,
                                                temperature=c[..., 2]/CP, skin=f)

        for hot in (.99, 1.001):
            u, c = state(f, hot, .25)
            q = jnp.array([[1., 0., hot, 0.]])
            s = local(q, c, model, None, skin=f)
            assert_allclose(s.temperature_ratio, hot)
            assert_allclose(s.chi, hot/.325)
            assert_allclose(4*np.pi*s.radius**3/3, .325/hot)
            a, b, book, peak = step(u, c)
            gain = max(0., 1.-hot**-1.5)
            self.assertLess(peak, model.step_fraction)
            assert_allclose(book.grow, gain, atol=1.e-14)
            assert_allclose(b[..., 2]-c[..., 2], CP*gain, atol=1.e-14)
            assert_allclose(a[:, 2]+b[..., 2]+book.radiation, u[:, 2]+c[..., 2], rtol=1.e-14)
            assert_allclose(a[:, 2]/(1.5*a[:, 0]), min(hot, 1.), rtol=1.e-12)

    def test_exposing_a_warmer_interior_moves_the_cutoff(self):
        f = (.9, .1)
        u, c = state(f, 1.01, 2.)
        for gain in (0., .0003):
            model = Clouds(0., 0., 1., 1., law=lambda *a: (gain, .005, 0.))
            a, b, book, peak = cloud_sources.exchange_cells(
                u, c, jnp.ones(1), jnp.zeros(1), 1., model, temperature=c[..., 2]/CP, skin=f)
            self.assertLess(peak, model.step_fraction)
            self.assertTrue(0. < book.loss.item() < .005)
            self.assertEqual(book.radiation.item() > 0., gain > 0.)
            hot = a[:, 2]/(1.5*a[:, 0])
            skin = b[..., -1]/(CP*f[-1]*b[..., 0])
            assert_allclose(hot, skin[0], rtol=1.e-10)
            assert_allclose(b[..., 6::2].sum(-1), b[..., 2], rtol=1.e-14)
            assert_allclose(a[:, 2]+b[..., 2]+book.radiation, u[:, 2]+c[..., 2], rtol=1.e-14)
            assert_allclose(a[:, 4::2].sum()+b[..., 5::2].sum(), 1., rtol=1.e-14)

    def test_return_of_a_whole_remnant(self):
        f = (.9, .1)
        u, c = state(f, 10., .25)
        c = c.at[..., -2].set(0.)  # tag the interior alone
        model = Clouds(0., 0., 2., 1., destroy_fraction=.499, law=lambda *a: (0., .005, 0.))
        a, b, book, peak = cloud_sources.exchange_cells(
            u, c, jnp.ones(1), jnp.zeros(1), 1., model, temperature=c[..., 2]/CP, skin=f)
        self.assertLess(peak, model.step_fraction)
        assert_allclose(b, 0.)
        assert_allclose(book.remnant[..., 0], .995)
        assert_allclose(a[:, :4], u[:, :4]+c[0, :, :4], rtol=1.e-14)
        assert_allclose(a[0, 4::2], np.asarray(f)*.9, rtol=1.e-14)
        assert_allclose(a[0, 5::2], 0.)

    def test_two_skin_thresholds_in_one_step(self):
        f = (.9, .1)
        u, c = state(f, 1.003, .4)
        extra_heat = CP*f[-1]*.002
        warmer = c.at[..., 2].add(extra_heat).at[..., -1].add(extra_heat)
        c = jnp.concatenate((warmer, c))
        model = Clouds(0., 0., Sizes((1., 2.), (.5, .5)), 1.,
                       law=lambda *a: (.005, 0., 0.))
        a, b, book, peak = cloud_sources.exchange_cells(
            u, c, jnp.ones(1), jnp.zeros(1), 1., model, temperature=c[..., 2]/CP, skin=f)
        self.assertLess(peak, model.step_fraction)
        first = 1.-(1.002/1.003)**1.5
        total = 1.-1.003**-1.5
        assert_allclose(book.grow[:, 0], [first/2, total-first/2], rtol=1.e-11)
        assert_allclose(a[:, 2]/(1.5*a[:, 0]), 1., rtol=1.e-13)
        assert_allclose(b[..., 6::2].sum(-1), b[..., 2], rtol=1.e-14)
        assert_allclose(a[:, 2]+(b[..., 2]+book.radiation).sum(0),
                        u[:, 2]+c[..., 2].sum(0), rtol=1.e-14)
