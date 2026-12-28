"""Static Lyα escape tested against Monte Carlo and diffusion limits."""

import unittest

import numpy as np

from rincewind.radiation.lyman import sphere


def close_budget(light):
    np.testing.assert_allclose(light.escape + light.absorbed.sum() + light.converted.sum(),
                               1., rtol=1.e-9)
    assert light.spectrum.min() >= 0.
    assert light.spectrum[-2:].sum() < 1.e-10


class Lyman(unittest.TestCase):
    def test_monte_carlo_spheres(self):
        # Forero-Romero et al. (2011), Table A1. Both depths are radial.
        for tau, dust, uniform, point in [(1.e6, .05, .803, .664),
                                           (1.e7, .05, .720, .493),
                                           (1.e7, .20, .407, .111),
                                           (1.e7, .50, .224, .014)]:
            for central, expected in [(False, uniform), (True, point)]:
                light = sphere(tau / 5.88e-14, 1.e4, dust, central=central)
                close_budget(light)
                self.assertAlmostEqual(light.escape, expected, delta=.015)

    def test_large_depth(self):
        # Lao & Smith (2020), Eqs. 91–101, in Doppler units.
        tau = 1.e10
        for central, path, hits, peak in [(False, .423, .505, .603),
                                          (True, .901, .958, .931)]:
            light = sphere(tau / 5.88e-14, 1.e4, 0., central=central)
            close_budget(light)
            scale = np.cbrt(light.a_tau[0])
            self.assertAlmostEqual(light.path[0] / scale, path, delta=.008)
            self.assertAlmostEqual(light.encounters[0] / tau, hits, delta=.008)
            k = np.argmax(light.spectrum / np.diff(light.speed))
            x = light.speed[k:k+2].mean() / 1.285e6
            self.assertAlmostEqual(x / scale, peak, delta=.045)

        # Nebrin et al. (2025), Eq. 27. For this destruction rate the
        # uniform-source sum reduces to 6 / pi² times sum(1 / (n*(n+1))).
        q = sphere(tau / 5.88e-14, 1.e4, 0., conversion=np.sqrt(2*np.pi/3) / tau)
        close_budget(q)
        self.assertAlmostEqual(q.escape, 6 / np.pi**2, delta=.005)

    def test_split_identical_gas(self):
        width = np.array([.8, .2])
        a = sphere(1.e20, 1.e4, .1)
        b = sphere(width * 1.e20, 1.e4, width * .1, edges=[0., .8, 1.])
        np.testing.assert_allclose(a.escape, b.escape, atol=.002)
        np.testing.assert_allclose(a.path.sum(), b.path.sum(), rtol=.004)

    def test_illuminated_skin(self):
        def solve(source, samples):
            return sphere([2.e21, 7.e19], [200., 8000.], [.25, .02], dispersion=3.e5,
                          conversion=[1.e-9, 0.], edges=[0., .9, 1.], source=source,
                          samples=samples)

        skin = solve([0., 1.], (32, 84))
        core = solve([1., 0.], (32, 84))
        self.assertGreater(skin.escape, 5. * core.escape)
        self.assertGreater(skin.absorbed[0], .10)
        self.assertGreater(core.converted[0], .02)
        mixed = solve([1., 3.], (32, 84))
        np.testing.assert_allclose(mixed.absorbed, .25 * core.absorbed + .75 * skin.absorbed)
        np.testing.assert_allclose(mixed.spectrum, .25 * core.spectrum + .75 * skin.spectrum)
        for samples in [(64, 84), (32, 168)]:
            q = solve([0., 1.], samples)
            close_budget(q)
            np.testing.assert_allclose(q.absorbed, skin.absorbed, atol=.002)
            np.testing.assert_allclose(q.converted, skin.converted, atol=.0001)

    def test_invalid_cloud(self):
        for kw in [dict(source=0.), dict(central=True, source=1.),
                   dict(conversion=1.1), dict(edges=[0., 1., 1.]), dict(samples=(3, 80))]:
            with self.assertRaises(ValueError):
                sphere(1.e20, 1.e4, .1, **kw)
        with self.assertRaises(ValueError):
            sphere(0., 1.e4, .1)
