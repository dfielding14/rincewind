"""Stationary passive transport in a replenished source."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import solve_continuous_lyapunov
from scipy.optimize import brentq

from rincewind.source_mixing import stationary_diffusivity


def covariance_estimate(k, f, wavelength, cs, time):
    """Integrate the velocity correlations of the two damped oscillators."""
    theta = 1 / time
    beta = 4 * theta / 3
    wave = 2 * np.pi / wavelength
    turn = wave * np.sqrt(k * (1 - f) / 3)
    loss = theta * np.eye(2)
    drive = np.diag([1., 0.])

    def transverse(nu):
        return np.array([[-beta, -turn], [turn, -nu]])

    def mismatch(nu):
        # Match the discounted squared response to the force memory integral.
        gram = solve_continuous_lyapunov(transverse(nu) - loss / 2, -drive)
        return gram[0, 0] - 1 / (theta + nu)

    nu = brentq(mismatch, 0., 2 * beta + turn + theta)
    lag_t = np.linalg.solve(loss - transverse(nu), drive)[0, 0]
    omega = wave * np.sqrt(cs**2 + 10 * k / 9)
    sound = np.array([[-beta, -omega], [omega, -5 * theta / 3]])
    cov = solve_continuous_lyapunov(sound, -drive)
    lag_l = np.linalg.solve(loss - sound, cov)[0, 0] / cov[0, 0]
    return 2 * k / 3 * ((1 - f) * lag_t + f * lag_l)


class SourceMixing(unittest.TestCase):
    def test_covariances_and_units(self):
        fractions = [0., .37, 1.]
        expected = [covariance_estimate(12., f, 7., 2., .4) for f in fractions]
        # Convert pc and Myr to cm and s, including the specific energy.
        for length, time in [(1., 1.), (3.086e18, 3.156e13)]:
            speed = length / time
            d = stationary_diffusivity(12 * speed**2, longitudinal=fractions,
                                       wavelength=7 * length, sound_speed=2 * speed,
                                       residence_time=.4 * time)
            assert_allclose(d * time / length**2, expected, rtol=1.e-10)

    def test_quiescent_and_long_wave(self):
        k = np.array([[0.], [3.]])
        t = np.array([.2, .5, 2.])
        d = stationary_diffusivity(k, longitudinal=[0., .5, 1.], wavelength=1.e10,
                                   sound_speed=0., residence_time=t)
        assert_allclose(d, 2 * k * t / 7, rtol=1.e-10, atol=0.)

    def test_invalid_inputs(self):
        valid = dict(k=1., longitudinal=.4, wavelength=2., sound_speed=1., residence_time=1.)
        invalid = dict(k=[-1.], longitudinal=[-.01, 1.01], wavelength=[0., -1.],
                       sound_speed=[-1.], residence_time=[0., -1., np.inf])
        for key, values in invalid.items():
            for value in values + [np.nan]:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    stationary_diffusivity(**(valid | {key: [valid[key], value]}))

    def test_range_at_unknown_partition(self):
        f = np.linspace(0., 1., 41)
        waves = np.geomspace(.01, 100., 20)[:, None]
        for cs in (0., 1., 30.):
            d = stationary_diffusivity(1., longitudinal=f, wavelength=waves,
                                       sound_speed=cs, residence_time=1.)
            self.assertTrue(np.all((d > 0.) & (d < 2 / 7)))
            self.assertTrue(np.all(np.diff(d, axis=1) < 0.))
