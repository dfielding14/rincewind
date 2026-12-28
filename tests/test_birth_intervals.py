"""Conservation and restarts when entire birth intervals move at once."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind import radhydro as rh
from rincewind.cascade import Cascade
from rincewind.clouds import Clouds, Sizes
from rincewind.radhydro import cohorts, matter, occupied

R = 1.e18


class BirthTests(unittest.TestCase):
    def test_clock(self):
        for n, t in [(1.5, 3.), (0, 3.), (2, -1.), (1, np.nan)]:
            with self.assertRaises(ValueError):
                rh.BirthIntervals(n, t)
        clock = rh.BirthIntervals(3, .1, origin=3.)
        assert_allclose(clock._end(.21, .5), .3)
        self.assertEqual(clock._end(.21, .25), .25)
        assert_allclose(clock._end(np.nextafter(.3, 0.), .5), .4)
        with self.assertRaises(ValueError):
            rh.StrippedGas(cohorts=clock, residence=(1.,))
        clouds = Clouds(0., 0., Sizes([1., 2., 3.], [1., 0., 0.]), 1.)
        with self.assertRaisesRegex(ValueError, "birth mass"):
            rh.Medium(clouds=clouds, stripped=rh.StrippedGas(cohorts=rh.BirthIntervals(1, 1.)))

    def test_only_the_oldest_two_join(self):
        size = Sizes([1.e29]*4, [1., 0., 0., 0.])
        law = rh.StrippedGas(cohorts=rh.BirthIntervals(2, 1.e6))
        seed = rh.CloudSeed(np.array([1., 1., 2., 3.])[:, None]*1.e-25,
                            velocity=[[0.], [1.e6], [2.e6], [-1.e6]], temperature=1.e3)
        motion = Cascade(.1, R/2.)
        for pressure in [{}, dict(response=.3), dict(displacement=rh.Displacement(1.e24))]:
            model = rh.Medium(clouds=Clouds(0., 0., size, 8.e11), stripped=law,
                              internal=rh.CloudTurbulence(2.e5), layers=2,
                              turbulence=motion, **pressure)
            wind = rh.Wind(np.linspace(0., 2.*R, 4), R, rh.hydrogen(), medium=model)
            start = wind.initial(.1, 1.e6, 5.e7, ions=[0., 1.],
                                 eddies=(3.e6, .1*R), clouds=seed)
            g, old = wind.grid(start), start.medium
            F = jnp.ones_like(old.flux)*jnp.repeat(jnp.arange(4.), 2)[None, :, None]
            end = cohorts.shift(g, model, start._replace(medium=old._replace(flux=F)))
            new = end.medium
            assert_allclose(matter.streams(new.flux, model.layers)[:, 0, 0, 0],
                            [0., 1., 1., 2.6])
            assert_allclose(new.cold[1], 0.)
            assert_array_equal(new.cold[2, :, :2], old.cold[1, :, :2])
            for i, name in enumerate(("mass", "momentum", "energy")):
                assert_allclose(wind.residuals(end)[name]/start.initial[i], 0., atol=1.e-12)
            if model.displacement:
                before = occupied.common_energy(g, start.U, old.cold)
                after = occupied.common_energy(g, end.U, new.cold)
                loss = .5*old.cold[2, :, 0]*.6*(3.e6)**2
                assert_allclose(after, before+loss)
                # The unchanged parent compresses adiabatically.
                assert_allclose(new.cloud_K[0]/old.cloud_K[0],
                                np.broadcast_to((after/before)[:, None]**.4, (3, 2)))
            else:
                assert_array_equal(new.cold[2], old.cold[1])
            if model.response:
                assert_allclose(new.cloud_K.sum(0), old.cloud_K.sum(0))
                assert_allclose(new.cloud_V.sum(0), old.cloud_V.sum(0))
            if not pressure:
                h = matter.layers(old.cold[2:, :, 5:], model.layers)[..., -1].sum(0)
                end_h = matter.layers(new.cold[-1, :, 5:], model.layers)[..., -1]
                assert_allclose(new.cloud_K[-1], old.cloud_K[2:].sum(0)*(h/end_h)**(2./3.))

    def test_restart_at_a_transfer(self):
        self.check_restart(2)

    def test_restart_with_entropy_selection(self):
        self.check_restart(3, entropy_after=1)

    def check_restart(self, count, **options):
        width = 5.e6
        detached = 2*(count+1)
        stop = (count+1.1)*width
        ratios = rh.MixingRatios.lognormal(1., 2)
        law = rh.StrippedGas(cohorts=rh.BirthIntervals(count, width, **options),
                             ratios=ratios, sampling=rh.EnthalpySampling(1., 1.e14))
        sizes = Sizes([1.e29]+[1.e28]*detached, [1.]+[0.]*detached)
        model = rh.Medium(clouds=Clouds(0., 0., sizes, 8.e11), stripped=law, response=.3)
        wind = rh.Wind(np.linspace(0., 2.*R, 4), R, rh.hydrogen(), medium=model)
        seed = rh.CloudSeed([[1.e-25]]+[[0.]]*detached, velocity=1.e6, temperature=1.e3)
        start = wind.initial(.1, 1.e6, 5.e7, ions=[0., 1.], clouds=seed)
        first = wind.advance(start, width)
        assert_array_equal(first.medium.cold[1:3], 0.)
        self.assertTrue(np.all(first.medium.cold[3:5, :, 0] > 0.))
        assert_array_equal(first.medium.cold[5:], 0.)
        with TemporaryDirectory() as folder:
            file = Path(folder)/"stage.npz"
            wind.save(first, file)
            end = wind.advance(wind.resume(file), stop)
        self.assertTrue(np.all(end.medium.cold[..., 0] > 0.))
        direct = wind.advance(start, stop)
        for a, b in zip(jax.tree.leaves(end), jax.tree.leaves(direct)):
            assert_array_equal(a, b)
        for i, name in enumerate(("mass", "momentum", "energy")):
            assert_allclose(wind.residuals(end)[name]/start.initial[i], 0., atol=1.e-10)


if __name__ == '__main__':
    unittest.main()
