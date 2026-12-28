import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.emission_moments import line, summarize


def direct(weights, velocity, dispersion=0.0):
    power = weights.sum()
    p = weights / power
    mean = p @ velocity
    width = np.sqrt(p @ ((velocity - mean)**2 + dispersion**2))
    return power, mean, width


class TestEmissionMoments(unittest.TestCase):
    def test_correlated_velocity_and_dispersion(self):
        x = np.linspace(2, 7, 73)
        t = 10**x
        w = np.exp(-0.4 * (x - 4)**2)
        v = 120 * x + 90 * np.sin(x)
        s = 7 * x

        # The amplitude is quadratic in log T, so three nodes suffice.
        def rate(t):
            return (1 + (np.log10(t) - 3)**2)**2

        for scale in (1.0, 1.e-90, 1.e50):
            record = summarize(t, scale * w, v, s, nodes=3)
            self.assertEqual(len(record.temperature), 3)
            got = line([(record, rate)])
            assert_allclose(got, direct(scale * w * rate(t), v, s), rtol=2.e-13)
            # Power alone is exact even at degree five.
            power, _, _ = line([(record, lambda t: np.log10(t)**5)])
            assert_allclose(power, scale * (w @ x**5), rtol=2.e-13)

    def test_add_light_from_two_parents(self):
        # Include local widths and the separation of the two centroids.
        a = summarize(1.e6, [1, 2], [-200, 10], 15)
        b = summarize(1.e4, [4, 1], [90, 220], 30)
        self.assertEqual(len(a.weight), 1)
        got = line([(a, lambda t: 5), (b, lambda t: 2)])
        want = direct(np.array([5, 10, 8, 2]), np.array([-200, 10, 90, 220]),
                      np.array([15, 15, 30, 30]))
        assert_allclose(got, want, rtol=1.e-13)

    def test_rare_emitting_ions(self):
        gas = summarize([100., 100., 1.e4, 1234.5], [1., 2., 1., 1.e-40], [1., 3., 10., 12.])
        got = line([(gas, lambda T: T == 1234.5)])
        self.assertEqual(len(gas.weight), 3)
        assert_allclose(got[:2], [1.e-40, 12.])
        self.assertLess(got[2], 1.e-12)

    def test_narrow_velocity_distribution(self):
        T = np.geomspace(100, 1.e8, 79)
        v = 1.e8 + np.sin(np.log(T))
        q = summarize(T, 1, v, dispersion=.5)
        _, center, width = line([(q, lambda t: 1)])
        assert_allclose(center, v.mean(), atol=1.e-7, rtol=0)
        assert_allclose(width, np.hypot(v.std(), .5), atol=1.e-7, rtol=0)

    def test_positive_velocity_weights(self):
        T = np.geomspace(1.e3, 1.e7, 45)
        v = np.sin(np.arange(len(T)))
        gas = summarize(T, T**(-0.2), v)
        self.assertEqual(sum(x.size for x in vars(gas).values()), 54)
        for node in gas.temperature:
            power, speed, width = line([(gas, lambda t: t == node)])
            self.assertGreater(power, 0)
            self.assertTrue(v.min() <= speed <= v.max())
            self.assertLessEqual(width**2, (v.max() - speed) * (speed - v.min()))

    def test_two_nodes_can_miss_wings_at_exact_power(self):
        T = np.array([1.e4, 1.e5, 1.e6])
        w = np.array([0.005, 0.99, 0.005])
        v = np.array([1000., 0., 1000.])

        def rate(t):
            return (np.log10(t) - 5)**2

        two = summarize(T, w, v, nodes=2)
        assert_allclose(line([(two, rate)]), [.01, 10., 1000 * np.sqrt(.0099)])
        full = summarize(T, w, v)
        assert_allclose(line([(full, rate)]), direct(w * rate(T), v), atol=1.e-9)

    def test_empty_weights_and_dark_line(self):
        empty = summarize(0., [0., 0.], np.nan)
        gas = summarize([0., 123.], [0., 8.], [np.nan, 20.])
        assert_allclose(line([(empty, None), (gas, lambda t: 1.)]), [8, 20, 0])
        for components in ([], [(empty, None)], [(gas, lambda t: 0.)]):
            power, speed, width = line(components)
            self.assertEqual(power, 0)
            self.assertTrue(np.isnan(speed) and np.isnan(width))

    def test_validation(self):
        for inputs in [(0, 1, 2), (1, -1, 2), (1, 1, 2, -1), (1, np.nan, 2),
                       (1, 1, np.nan)]:
            with self.assertRaises(ValueError):
                summarize(*inputs)
        for nodes in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                summarize(1, 1, 2, nodes=nodes)
        record = summarize(1, 1, 2)
        for value in (-1, np.nan, [1, 2]):
            with self.assertRaises(ValueError):
                line([(record, lambda t: value)])


if __name__ == "__main__":
    unittest.main()
