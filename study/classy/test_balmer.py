"""Independent checks of the slit integrals, line cancellation and likelihood."""
import unittest
from io import StringIO

import numpy as np
from scipy.special import ndtr

from .balmer import (
    Balmer,
    KPC_PER_ARCSEC,
    L_UNIT,
    S_INST,
    filtered_bins,
    ring_table,
    uniform_cdf,
)
from .balmer_data import C, EDGES, RATIO, TABLE, W0, measure
from .balmer_bound import contrast, maximum_slit, response_limit


class TestBalmer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.edges = np.linspace(0.27, 2.7, 61)
        cls.ha = Balmer(cls.edges)

    def test_extraction(self):
        small = measure(central=True)["sides"].sum(0)
        f = self.ha.flux[4:7].sum()
        self.assertAlmostEqual(f, 32.6412, places=4)
        self.assertAlmostEqual(small[4:7].sum() / f, 0.72146, places=5)

    def test_cancel_doublet(self):
        # Add a shifted doublet with kinematics unrelated to hydrogen and
        # a sloping continuum. Integrate Gaussians over the wavelength pixels.
        wave = np.loadtxt(TABLE, delimiter=",", skiprows=1, usecols=0)
        v = C * np.log((wave[:, None] + [-0.1, 0.1]) / W0)

        def gaussian(speed, sigma):
            return np.diff(ndtr((v - speed) / sigma)).ravel() / 0.2

        y = 2 + 0.009 * (wave - W0) + 130 * gaussian(0.0, 310.0)
        for rest, flux in [(6548.05, 30.0), (6583.45, 30.0 * RATIO)]:
            y += flux * gaussian(C * np.log(rest / 6562.801) - 70.0, 190.0)
        f = StringIO()
        np.savetxt(f, np.column_stack([wave, y, y, y, y]), delimiter=",", header="test")
        f.seek(0)
        obs = measure(table=f)["sides"].sum(0)
        target = 130 * filtered_bins(np.array([0.0]), np.array([310.0]), self.ha.base)[0]
        np.testing.assert_allclose(obs, target, atol=0.008, rtol=0.0)

    def test_point_source(self):
        # Integrate the Moffat directly over the shifted and nodded rectangle.
        g, w = np.polynomial.legendre.leggauss(60)
        x = g[:, None] * 0.45 - 0.20
        y = g[None, :] * 1.68 - 0.054
        a2 = (0.992 / 2.0) ** 2 / (2 ** (1 / 2.88) - 1)

        def image(offset):
            return 1.88 / (np.pi * a2) * (1 + (x * x + (y + offset) ** 2) / a2) ** -2.88

        val = 0.45 * 1.68 * w @ (image(0.0) - 0.5 * (image(4.0) + image(-4.0))) @ w
        t = ring_table(1.0, 0.992, 2.88, 0.2, 1.68, True)[1][0]
        np.testing.assert_allclose(t, val, atol=3e-5)

    def test_uniform_cdf(self):
        g, w = np.polynomial.legendre.leggauss(400)
        for v in (0.0, 130.0, 720.0, 1550.0):
            target = ndtr((EDGES[:, None] + v * g) / 19.0) @ w - 1.0
            np.testing.assert_allclose(uniform_cdf(EDGES, v, 19.0), target, atol=1.0e-8)

    def test_shell(self):
        # Direct angular averaging for a thin emitting shell. The outskirts
        # of the projected disk give the slowest light.
        t = ring_table(2.0, 0.992, 2.88, 0.0, 1.68, True)
        g, w = np.polynomial.legendre.leggauss(400)
        b = 2.6 * np.sqrt(1.0 - g**2) / KPC_PER_ARCSEC
        weights = w * np.interp(b, *t)
        hc = Balmer([2.59999, 2.60001])
        for v in [0.0, 192.0, 523.0, 1093.0]:
            p = hc.predict(v, L_UNIT, 9.0, filtered=False)
            target = np.diff(ndtr((EDGES[:, None] + v * g) / np.hypot(9.0, S_INST)) @ weights)
            np.testing.assert_allclose(p, target, atol=2.0e-4, rtol=0.0)

    def test_interpolation(self):
        h = self.ha
        fine = Balmer(self.edges, fast=False, n_angle=100)
        rng = np.random.default_rng(54)
        args = (rng.uniform(0, 1900, 60), 10 ** rng.uniform(38, 41, 60), rng.uniform(0, 101, 60))
        delta = h.predict(*args) - fine.predict(*args)
        self.assertLess(np.linalg.norm(h.whiten @ delta), 0.04)

    def test_luminosity_floor(self):
        h = self.ha
        w = contrast()
        self.assertLess((h.narrow(np.linspace(20.0, 72.0, 200)) @ w).max(), 1.0e-10)
        self.assertAlmostEqual(response_limit(w, h.base), 1.0)
        self.assertLess(h.throughput.max(), maximum_slit())
        self.assertAlmostEqual((w @ h.flux) * L_UNIT / maximum_slit() / 1.0e41, 4.460, places=3)

    def test_likelihood(self):
        h = self.ha
        fine = Balmer(self.edges, prior_steps=108)
        rng = np.random.default_rng(37)
        for p in [np.zeros_like(h.flux), 105 * h.narrow(180.0), h.flux]:
            self.assertAlmostEqual(h.loglike(p), fine.loglike(p), delta=1.0e-3)
            draw = h.sample_nuisance(p, rng)
            self.assertGreater(draw["narrow_flux"], 0.0)
            self.assertGreater(draw["calibration"], 0.0)
        p = h.flux - 161 * h.narrow(58.0)
        fit = h.nuisance(p)
        self.assertAlmostEqual(fit["calibration"], 1.0, delta=0.01)
        self.assertAlmostEqual(fit["narrow_sigma"], 58.0, delta=0.1)
