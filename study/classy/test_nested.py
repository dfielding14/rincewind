"""Silicon likelihood, projection and two nested Poisson screens."""
import unittest

import numpy as np
from scipy.integrate import quad, trapezoid
from scipy.stats import multivariate_normal

from .nested import Silicon, aperture, chord
from .nested_check import hydrogen, reference, spectrum


class TestNested(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.edges = [.27, .43, .71, 1.1, 2.7]
        cls.si = Silicon(cls.edges)
        cls.args = ([290., 315., 380., 620.], 4., 3., 2e13, 85., 8., 62., 19.)

    def test_chords(self):
        for t in (0., 1.e-12, .01, .02, 1., 10., 100.):
            exact = quad(lambda x: 2*x * (-np.expm1(-x*t)), 0, 1)[0]
            np.testing.assert_allclose(chord(t), exact, rtol=1.e-9)

    def test_annulus_and_column_integrals(self):
        edges = np.asarray(self.edges)
        a = self.si
        w, path, mu = aperture(edges, "nuv", 8)
        np.testing.assert_allclose(w @ path, a.meanpath)
        np.testing.assert_allclose(w @ (path*mu), a.weight @ (a.path*a.mu))
        self.assertTrue(np.all((mu >= 0) & (mu <= 1)))
        col = a.columns(*self.args, diameter_NH=1.e18)
        self.assertAlmostEqual(col["ne_eff"], 85.)
        self.assertAlmostEqual(col["NH"] / 1.e18, a.meanpath.sum() * 4/9 * 4*3)
        self.assertTrue(0 < col["NH_blue"] < col["NH"])
        self.assertLess(col["cover_clouds"], col["cover_independent"])
        self.assertLess(col["cover_clouds"], col["cover_groups"])

    def test_likelihood_and_withheld_line(self):
        a = self.si
        p = a.predict(*self.args)
        mean, cov = a.check(p)
        self.assertEqual(a.nfit, 24)
        self.assertEqual(tuple(a.line[~a.use]), (1309,)*5)
        full = multivariate_normal.logpdf(a.flux, p, a.covariance(p))
        test = multivariate_normal.logpdf(a.flux[~a.use], mean, cov)
        self.assertAlmostEqual(a.loglike(p), full-test, places=10)
        p[-5:] = np.nan
        self.assertAlmostEqual(a.loglike(p), full-test, places=10)

    def test_nested_shadow_and_thin_limits(self):
        transmissions = []
        for law in ("grouped", "independent", "thin"):
            a = Silicon(self.edges, mode=law)
            bins, ref = a.predict(*self.args, absolute=True)
            transmissions.append(np.r_[bins, ref])
        # Every saturation step reduces absorption before normalization.
        self.assertLess(np.max(np.diff(transmissions, axis=0)), 1.e-7)
        self.assertGreater((transmissions[0]-transmissions[1]).max(), .01)
        # At fixed column, many optically thin groups recover a smooth screen.
        scaled = list(self.args)
        scaled[1] *= 1.e7
        scaled[3] /= 1.e7
        np.testing.assert_allclose(self.si.predict(*scaled), a.predict(*self.args), atol=2.e-7)
        scaled[1] = 0.
        np.testing.assert_allclose(self.si.predict(*scaled), 1.)

    def test_independent_transfer(self):
        # The intrinsic 1265 lines overlap, and fragments also move
        # relative to one another. Compare direct and Fourier convolution.
        a = Silicon(self.edges, dv=3., gradient=True)
        args = self.args[:5] + (35., 29., 60.)
        np.testing.assert_allclose(a.predict(*args), reference(a, *args), atol=2.e-4)

    def test_true_hydrogen_columns(self):
        s = Silicon(self.edges, gradient=True)
        v = np.arange(-1500., 1501.)
        col = s.columns(*self.args, diameter_NH=2.e18)
        profile = hydrogen(s, self.args, 2.e18, v)
        np.testing.assert_allclose(trapezoid(profile, v), col["NH"], rtol=1.e-6)
        np.testing.assert_allclose(trapezoid(profile[v>=0], v[v>=0]), col["NH_blue"], rtol=1.e-6)

    def test_extra_window(self):
        # Additional windows are predictions only.
        a = self.si
        bins, _ = a.predict(*self.args, absolute=True)
        from .nested import HERE
        with np.load(HERE / "data/nested_cos.npz") as data:
            w = data["wave"][:data["count"][0]]
        np.testing.assert_allclose(spectrum(a, self.args, 1193, w).mean(), bins[0], atol=2.e-5)

    def test_narrow_accelerating_wind(self):
        # A linear velocity law should give nearly the same continuous
        # spectrum whether sampled in 8 or 160 shells.
        flux = []
        for n in (8, 160):
            a = Silicon(np.linspace(1., 2., n+1), source="point", dv=1., gradient=True)
            args = (200*a.r, 30./n, 2., 3.e13, 100., 2.43, 0.)
            flux.append(a.predict(*args))
        np.testing.assert_allclose(*flux, atol=3.e-4)

    def test_inputs(self):
        with self.assertRaises(ValueError):
            Silicon([1., 2., 1.])
        with self.assertRaises(ValueError):
            self.si.predict(1., 1., 1., 1., 1., 1., -1.)


if __name__ == "__main__":
    unittest.main()
