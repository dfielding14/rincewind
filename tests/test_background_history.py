"""An isotropic sky with a different light curve in each photon group."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind.clouds import Clouds
from rincewind.radhydro import CloudSeed, Medium, Wind, hydrogen, intensity
from test_radhydro_scattering import mixture

AGE = 1.e7*np.array([1., 2., 4.])
SKY = 1.e5*np.array([[0., 1.], [4., 3.], [0., 5.]])


def wind(sky, **options):
    return Wind(np.linspace(0., 2.e18, 5), 1.e18, hydrogen([14., 18., 30.]),
                age=AGE, background=sky, self_light=False, **options)


class BackgroundHistory(unittest.TestCase):
    def test_initial_balance_and_snapshot(self):
        w = wind(SKY)
        assert_array_equal(w.background(0.), SKY[0])
        assert_array_equal(w.background(5.e7), SKY[-1])
        time, sky = 3.5e7, [1.e5, 4.5e5]
        assert_array_equal(w.background(time), sky)
        s = w.initial(1., 1.e4, time=time)
        fixed = wind(sky).initial(1., 1.e4, time=time)
        assert_array_equal(s.flux, fixed.flux)
        assert_array_equal(s.ions, fixed.ions)
        image = intensity(w, s, [0., 2.e18], transmission=True)
        assert_allclose(image["background"], image["transmission"]*sky, rtol=1.e-13)

    def test_finite_light_and_restart(self):
        def setup(sky):
            return wind(sky, light_travel=True, photons=1.e43)

        w = setup(SKY)
        start = w.initial(1., 1.e4, time=1.5e7, ions=[1., 0.])
        fixed = setup([2.e5, 2.e5]).initial(1., 1.e4, ions=[1., 0.])
        for a, b in zip(start.stored, fixed.stored):
            assert_array_equal(a, b)
        end = w.advance(start, 5.e7)
        # Integrate the sky by trapezoids from 1.5 to 2 to 4 to 5, in units of 10^7 s.
        incoming = np.pi*w.inputs.grid.area[-1]*1.e12*np.array([5.5, 14.25])
        assert_allclose(end.photons[0], incoming+3.5e50, rtol=1.e-13)
        assert_allclose(w.residuals(end)["photons"]/end.photons[0], 0., atol=1.e-12)

        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"wind.npz"
            w.save(w.advance(start, AGE[1]), path)
            changed = SKY.copy()
            changed[-1, 0] += 1.
            with self.assertRaisesRegex(ValueError, "setup"):
                setup(changed).resume(path)
            copy = setup(SKY)
            restarted = copy.advance(copy.resume(path), 5.e7)
        jax.tree.map(assert_array_equal, end, restarted)

    def test_clouds_and_scattered_light(self):
        net, dust = mixture()
        model = Medium(dust=dust, scattering=True, clouds=Clouds(0., 2.e6, 1.e33, 7.e11))
        w = Wind(np.linspace(0., 6.e20, 5), 3.e20, net, medium=model,
                 age=[0., 1.e7], background=[[0., 0.], [2., 4.]])
        s = w.initial(.2, 1.e6, clouds=CloudSeed(1.e-26, 1.e7))
        end = w.advance(s, 5.e6)
        self.assertTrue(np.any(end.medium.flux > 0.))
        # The step sees the midpoint sky. The observer sees the sky at the end.
        incoming = np.pi*w.inputs.grid.area[-1]*5.e6*np.array([.5, 1.])
        assert_allclose(end.photons[0], incoming, rtol=1.e-13)
        image = intensity(w, end, [0.], transmission=True)
        assert_allclose(image["background"], image["transmission"]*[1., 2.])
        self.assertTrue(np.all(image["scattered"] > 0.))

    def test_repeated_spectra_use_fixed_inputs(self):
        fixed = wind(SKY[1])
        repeated = wind(np.tile(SKY[1], (len(AGE), 1)))
        jax.tree.map(assert_array_equal, fixed.inputs, repeated.inputs)

    def test_invalid_histories(self):
        for sky in ([1., 2., 3.], SKY[:1], SKY[:, :1], SKY[None], -SKY,
                    np.full_like(SKY, np.inf), np.full_like(SKY, np.nan), SKY*1j):
            with self.subTest(sky=sky), self.assertRaisesRegex(ValueError, "background"):
                wind(sky)
        with self.assertRaisesRegex(ValueError, "zero incident light"):
            wind([[0., 0.], [0., 1.], [0., 0.]], mode="cie")
