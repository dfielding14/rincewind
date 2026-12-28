"""Choosing which older streams to combine, at fixed pressure or volume."""

import unittest

import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind import radhydro as rh
from rincewind.clouds import Clouds, Sizes
from rincewind.radhydro import cohort_entropy as entropy, cohorts, matter


def setup(response):
    R = 1.e18
    clock = rh.BirthIntervals(3, 1.e6, entropy_after=1)
    law = rh.StrippedGas(cohorts=clock, ratios=rh.MixingRatios.lognormal(1., 2))
    size = Sizes([1.e29]*9, [1.]+[0.]*8)
    model = rh.Medium(clouds=Clouds(0., 0., size, 8.e11), stripped=law,
                      internal=rh.CloudTurbulence(2.e5), layers=2, response=response)
    wind = rh.Wind(np.linspace(0., 2.*R, 4), R, rh.hydrogen(), medium=model)
    # Order by age, then speed. The closest eligible pair is different
    # at each of the two birth speeds. Include a little recoil in each.
    u = np.array([1, 3, 1, 3, 1, 4, 8, 9, 9])[:, None]*1.e5
    seed = rh.CloudSeed(np.arange(1., 10.)[:, None]*1.e-26, velocity=u, temperature=1.e3)
    return wind, wind.initial(.1, 1.e6, 5.e7, ions=[0., 1.], clouds=seed)


def thermal_entropy(wind, state):
    """Compute from the measured phase temperatures and number densities."""
    a = wind.phases(state)
    V = a['mass']/a['density']
    ions = (a['density'][..., None]*a['fractions'])*wind.inputs.plasma.weight
    number = np.concatenate((ions, a['ne'][..., None]), axis=-1)
    T = np.maximum(a['temperature'][..., None], 1.)
    return np.sum(V[..., None]*number*(1.5*np.log(T)-np.log(np.maximum(number, 1.e-270))))


class EntropyTests(unittest.TestCase):
    def test_trace_population_and_near_equal_temperatures(self):
        N = jnp.array([[1., 0.], [1.e-20, 0.]])
        E = jnp.array([1., 1.e-18])
        s = entropy.produced(N, E, N.sum(-1), 0., 1)
        assert_allclose(s, 1.5e-20*(99.-np.log(100.)), rtol=2.e-14)

        eps = 2.**-25
        s = entropy.produced(jnp.ones((2, 1)), jnp.array([1.-eps, 1.+eps]),
                             jnp.ones(2), 0., 1)
        assert_allclose(s, -1.5*np.log1p(-eps**2), rtol=1.e-14)

    def test_species_and_recoil(self):
        N = jnp.eye(2)
        E = V = jnp.ones(2)
        assert_allclose(entropy.produced(N, E, V, 0., 1), 2.*np.log(2.))
        N = jnp.ones((2, 1))
        assert_allclose(entropy.produced(N, E, V, 2., 1), 3.*np.log(2.))
        assert_array_equal(entropy.produced(N, E, V, 0., 1), 0.)

    def test_two_speeds(self):
        for response in (None, .3):
            wind, start = setup(response)
            model, net = wind.options.medium, wind.inputs.plasma
            old = start.medium
            flux = jnp.ones_like(old.flux)*jnp.repeat(jnp.arange(9.), 2)[None, :, None]
            start = start._replace(medium=old._replace(flux=flux))
            cost = entropy.costs(model, old, net, 1, 2)
            assert_array_equal(entropy.choose(model, old, net, 1, 2), [1, 2])
            end = cohorts.shift(wind.grid(start), model, start, net)
            new = end.medium
            f = matter.streams(new.flux, model.layers)
            assert_allclose(f[:, 0, 0, 0], [0, 1, 2, 1, 2, 4.2, 4, 7, 7.125])
            assert_array_equal(new.cold[1:3], 0.)
            assert_array_equal(new.cold[7], old.cold[7])
            delta = thermal_entropy(wind, end)-thermal_entropy(wind, start)
            assert_allclose(delta, cost[1, 0]+cost[2, 1], rtol=2.e-10)
            for i, key in enumerate(("mass", "momentum", "energy")):
                assert_allclose(wind.residuals(end)[key]/start.initial[i], 0., atol=1.e-12)
            # No births since this shift. Neither column needs another merger.
            assert_array_equal(entropy.choose(model, new, net, 1, 2), [0, 0])

    def test_unsupported_options(self):
        for recent in (-1, 3, .5):
            with self.assertRaisesRegex(ValueError, "entropy_after"):
                rh.BirthIntervals(3, 1., entropy_after=recent)
        size = Sizes([1.e29]*5, [1.]+[0.]*4)
        law = rh.StrippedGas(cohorts=rh.BirthIntervals(3, 1., entropy_after=1))
        with self.assertRaisesRegex(ValueError, "dilute"):
            rh.Medium(clouds=Clouds(0., 0., size, 1.e11), stripped=law,
                      displacement=rh.Displacement(1.e24))


if __name__ == "__main__":
    unittest.main()
