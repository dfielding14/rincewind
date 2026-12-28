"""Homogeneous energy transfer, similarity decay and adiabatic transport."""

from functools import partial
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind import bands, cascade
from rincewind.cascade import Cascade
from rincewind.radhydro import gas


@partial(jax.jit, static_argnames="model")
def evolve(model, KL, f, stop, steps):
    """Advance unit mass for many steps, retaining the thermalized energy."""
    mass = jnp.ones(len(KL))

    def advance(i, state):
        KL, f, q = state
        after, new, heat = bands.decay(model, mass, KL, f, stop/steps)
        return after, new, q+heat

    return jax.lax.fori_loop(0, steps, advance, (KL, f, jnp.zeros_like(mass)))


class CascadeStages(unittest.TestCase):
    def test_shutoff_at_equal_power(self):
        law = Cascade(decay=.0856)
        KL = jnp.array([[.5, .5]])
        f = bands.developed(KL)
        _, _, rates = bands.fields(law, np.ones(1), KL, f)
        assert_allclose(rates, law.decay)
        dt = 1.e-5
        after, g, heat = evolve(law, KL, f, dt, 1)
        assert_allclose(heat/dt, law.decay, rtol=1.e-9)
        # The integral length immediately drops, heating initially stays flat.
        assert_allclose((after[0, 1]/after[0, 0]-1.)/dt, -law.decay, rtol=1.e-5)
        after, g, _ = evolve(law, KL, f, .5*3.**.5, 80)
        _, _, rates = bands.fields(law, np.ones(1), after, g)
        self.assertGreater(rates[0, 0, 2]/law.decay, .97)
        # At three initial 1D crossing times, Yoffe & McComb (2018), Figs. 6–7.
        after, g, heat = evolve(law, KL, f, 3.*3.**.5, 160)
        assert_allclose(after[0, 0]/.5, .323, rtol=.02)
        assert_allclose(after[0, 1]/after[0, 0], .841, rtol=.08)
        assert_allclose(after[:, 0]+heat, .5, rtol=1.e-14)

    def test_empty_receiver_and_unresolved_decay(self):
        KL = jnp.array([[.5, .75], [.5, .75], [0., 0.]])
        f = jnp.array([[[1., 0., 0.]], [[1., 1.e-24, 0.]], [[0., 0., 0.]]])
        law = Cascade(decay=3.**-1.5)
        after, g, heat = evolve(law, KL, f, .02, 100)
        # A smooth velocity equation populates an empty receiver immediately.
        assert_allclose(g[0, 0, 1:], [.02**2, .02**6/9.], rtol=.001)
        assert_allclose(g[0], g[1], rtol=1.e-9)
        self.assertGreater(heat[0], 0.)
        after, g, heat = evolve(law, KL, f, 1.e8, 1)
        self.assertTrue(np.all(g >= 0.))
        self.assertLess(after[0, 0], 1.e-12)
        assert_allclose(after[:, 0]+heat, KL[:, 0], rtol=1.e-14)
        assert_array_equal(after[2], 0.)
        assert_array_equal(g[2], 0.)

    def test_convergence_to_exact_growing_similarity_solution(self):
        # Along this exact solution the energy fractions stay constant.
        r = (5.**.5-1.)/2.
        fractions = np.array([r, 1., 2.+r])
        fractions /= fractions.sum()
        moment = np.dot(fractions, [1.5, 1., .5])
        Cd = .0856*(3.*r)**1.5*moment
        growth = 2.*Cd/3.  # k L^3 constant in this limit
        law = Cascade(decay=.0856, growth=growth)
        KL = jnp.array([[.5, .5]])
        f = fractions[None, None, :]
        exact, _ = cascade.decay(Cascade(decay=Cd, growth=growth), np.ones(1), KL, 8.)
        errors = []
        for n in (64, 128):
            after, g, q = evolve(law, KL, f, 8., n)
            assert_allclose(after[:, 0]+q, .5, rtol=1.e-14)
            errors.append(max(np.max(abs(after/exact-1.)), np.max(abs(g/f-1.))))
        self.assertLess(errors[1], 2.e-4)
        self.assertLess(errors[1]/errors[0], .26)
        # A tiny wake can undergo many turnovers in one gas step.
        exact, _ = cascade.decay(Cascade(decay=Cd, growth=growth), np.ones(1), KL, 1.e4)
        after, _, q = evolve(law, KL, f, 1.e4, 1)
        assert_allclose(after, exact, rtol=.03)
        assert_allclose(after[:, 0]+q, .5, rtol=1.e-14)

    def test_material_compression_and_upwind_partition(self):
        g = gas.grid(np.arange(9.), 1.)
        U = jnp.ones((8, 4))*g.volume[:, None]
        flow = jnp.zeros(9)
        KL = cascade.inject(.2*g.volume, 2.)
        f = bands.developed(KL).at[3, 0].set(jnp.array([0., 0., 1.]))
        step = jax.jit(cascade.advect)
        after, _, _, compressed = step(g, U, KL, flow, 1., g.volume/8., stages=f)
        assert_allclose(after, KL*np.array([4., 2.]))
        assert_allclose(compressed, f)
        _, _, _, carried = step(g, U, KL, flow.at[4].set(.1*g.volume[3]),
                                 1., g.volume, stages=f)
        assert_allclose(carried[:4], f[:4])
        self.assertGreater(carried[4, 0, 2], 1./3.)
        assert_allclose(carried[5:], f[5:])
