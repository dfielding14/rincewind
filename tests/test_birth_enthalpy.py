"""Change the distribution of new mixtures without moving existing ones."""

import unittest
import numpy as np
from numpy.testing import assert_allclose

from rincewind import radhydro as rh
from rincewind.cascade import Cascade
from rincewind.clouds import Clouds, Sizes
from rincewind.geometry import Flared


class BirthEnthalpy(unittest.TestCase):
    def test_constant_energy_in_each_mixture(self):
        # Two donor distributions over normal deviates, resolved to 7 sigma.
        width = 1.5
        z = np.linspace(-8., 9., 501)
        h = np.exp(-.5*(z-width)**2)
        c = np.exp(-.5*z**2)
        mix = rh.MixingRatios(c/c.sum(), h/h.sum())
        sampling = rh.EnthalpySampling(width, 1.e14)
        shift = np.array([[-.4, 0., .5, .6]])
        scale = sampling.reference*np.exp(width*shift)
        sample, requested = sampling._weights(mix, scale, 1)
        assert_allclose(requested, shift, atol=1.e-13)
        for donor in [sample.hot, sample.cold]:
            assert_allclose(donor.sum(0), 1.)
            assert_allclose(donor[len(z):], 0.)
            assert_allclose(donor[:, :, -2], donor[:, :, -1])
        y = (scale*sample.hot[:len(z)]/sample.cold[:len(z)])[:, 0]
        assert_allclose(y[:, 0], y[:, 1], rtol=1.e-10)
        assert_allclose(y[:, 2], y[:, 1], rtol=1.e-10)

    def test_three_shifts(self):
        f, sigma = .02, 1.3
        sample = rh.EnthalpySampling(sigma, 1.e14)
        d = rh.MixingRatios.lognormal(sigma, 193, stretch=1.8)
        c, h = np.asarray(d.cold), np.asarray(d.hot)
        x = f*h/((1.-f)*c + f*h)
        line = np.exp(-.5*((x-.06)/.01)**2)
        # At each displacement match two donor totals, the spread,
        # the line strength and its first speed moment.
        few, i = sample.compress(d, 15, hot_fraction=f, emission=line)
        self.assertLessEqual(len(i), 15)
        for shift in [0., sample.max_shift, -sample.max_shift]:
            scale = sample.reference*np.exp(sigma*shift)
            factor = (h/c)**(shift/sigma)
            # The mean supply ratio that keeps all speeds invariant.
            eta = (f/(1.-f))*(factor@h)/(factor@c)
            reference, _ = sample._weights(d, np.array(scale), 0)
            local, _ = sample._weights(few, np.array(scale), 0)
            mass = eta*reference.hot+reference.cold
            weight = eta*local.hot+local.cold
            assert_allclose(eta*local.hot/weight, x[i], rtol=1.e-9)
            for y in [x*x, line, x*line]:
                assert_allclose(weight@y[i], mass@y, rtol=1.e-9)

    def test_invalid_scale(self):
        for sigma, reference in [(0., 1.), (1., np.nan)]:
            with self.assertRaises(ValueError):
                rh.EnthalpySampling(sigma, reference)
        ratios = rh.MixingRatios((1., 0.), (0., 1.))
        with self.assertRaisesRegex(ValueError, "both donors"):
            rh.StrippedGas(ratios=ratios, sampling=rh.EnthalpySampling(1., 1.e13))

    def test_wind_with_a_finite_residence_time(self):
        R = 1.e18
        masses = Sizes([1.e29]+[1.e28]*6, [1.]+[0.]*6)
        law = rh.StrippedGas(surface=rh.SurfaceFeed(),
                            sampling=rh.EnthalpySampling(1., 1.e14),
                            ratios=rh.MixingRatios.lognormal(1., 3),
                            residence=(2.e7,), support=.2, stirring=.3)
        model = rh.Medium(clouds=Clouds(0., 0., masses, 8.e11), stripped=law,
                          internal=rh.CloudTurbulence(2.e5), turbulence=Cascade(.1, R/2.))
        wind = rh.Wind(np.linspace(0., 2.*R, 4), R, rh.hydrogen(),
                       medium=model, tube=8, geometry=Flared(R, 5.*R, omega=np.pi))
        seed = rh.CloudSeed([[1.e-25]]+[[0.]]*6, velocity=1.e6, temperature=1.e3)
        start = wind.initial(.1, 1.e6, 5.e7, ions=[0., 1.],
                             eddies=(3.e6, .1*R), clouds=seed)
        rates = rh.stripped_rates(wind, start)
        self.assertEqual(rates['birth_shift'].shape, (1, 3))
        H, C = rates['entrained'], rates['stripped']
        self.assertTrue(np.all(C[:3] > 0.))
        self.assertFalse(np.allclose(C[:3, 0]/C[:, 0].sum(), law.ratios.cold))
        assert_allclose(C[3:], 0.)
        assert_allclose(H[3:], 0.)
        heat = rates['slip_energy'].sum(0)
        spread = rates['drift_energy'].sum(0)
        assert_allclose(heat + spread, .5*(5.e7-1.e6)**2*H.sum(0)*C.sum(0)/(H+C).sum(0))
        end = wind.advance(start, 1.e7)
        self.assertTrue(np.all(end.medium.cold[:, :, 0] > 0.))
        error = wind.residuals(end)
        for i, name in enumerate(('mass', 'momentum', 'energy')):
            assert_allclose(error[name]/start.initial[i], 0., atol=1.e-10)


if __name__ == '__main__':
    unittest.main()
