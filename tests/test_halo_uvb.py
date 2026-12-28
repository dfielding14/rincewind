"""Photon counting and exterior ionization rates in a metagalactic sky."""

import os
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from study import halo_uvb as sky


class PhotonGrouping(unittest.TestCase):
    def test_flat_and_power_law(self):
        e = np.array([1., 3., 5., 11.])
        cuts = np.array([1., 2., 3., 7., 11.])
        for index in [-2., 0., 1.]:
            j = sky.PLANCK*e**index
            exact = np.diff(cuts**index)/index if index else np.diff(np.log(cuts))
            counts = sky.group(e, j, cuts)
            assert_allclose(counts, exact, rtol=2.e-14)
            energy, photons = sky.quadrature(e, j, cuts)
            assert_allclose(np.histogram(energy, cuts, weights=photons)[0], counts, rtol=1.e-13)

    def test_no_leakage_across_a_jump(self):
        e = [1., 2., 2., 8.]
        j = sky.PLANCK*np.array([1.e6, 1.e6, 1., 1.])
        counts = sky.group(e, j, [.5, 1., 2., 4., 9., 10.])
        assert_allclose(counts, np.log(2.)*np.array([0., 1.e6, 1., 1., 0.]), rtol=1.e-14)
        assert_allclose(sky.group(e, j, [.5, 10.]), counts.sum(), rtol=1.e-14)
        assert_allclose(sky.group(e, j, [12., 20.]), [0.])

    def test_segment_with_a_zero_sample(self):
        k = [1., 2., 4.]
        # Linear J in ln E also applies to subintervals with two positive ends.
        counts = sky.group([1., 4.], [0., 2.*sky.PLANCK], k)
        assert_allclose(counts, np.log(2.)*np.array([.5, 1.5]), rtol=1.e-14)
        with self.assertRaises(ValueError):
            sky.group(k, [1., -1., 0.], k)
        with self.assertRaises(ValueError):
            sky.group(k, [1., 0., 0.], [1., 1., 4.])

    def test_fg20_breaks_and_redshift_interpolation(self):
        e = sky.RY*np.array([.95, 1.01, 3.99, 4.01, 4.51, 10., 15.])
        j = sky.PLANCK*np.array([100., 1., 1., 2., 1., .5, .1])
        tables = np.array([0., 2.]), e, np.stack([j, 3*j]), None
        cuts = [13.60, e[1], 54.42, e[4], e[-1]]
        with patch.object(sky, "_tables", return_value=tables):
            step = sky.background(cuts, 1.)
            smooth = sky.background(cuts, 1., "fg20-smooth")
            assert_allclose(step[0], 2.*np.log(e[1]/13.60), rtol=2.e-14)
            assert_allclose(step[2], 4.*np.log(e[4]/54.42), rtol=2.e-14)
            self.assertLess(smooth[2], step[2])
            for z in (-1., 3., np.nan):
                with self.assertRaises(ValueError):
                    sky.background(cuts, z)
            with self.assertRaises(ValueError):
                sky.background(cuts, 1., "unknown")

    @unittest.skipUnless(os.environ.get("RINCEWIND_UVB"), "Set RINCEWIND_UVB to the data directory")
    def test_published_rates(self):
        from rincewind.radiation import atoms

        directory = os.environ["RINCEWIND_UVB"]
        cuts = np.r_[atoms.THRESHOLD, 5.e4]
        for model in ("FG20", "HM12"):
            for z in (0., 1., 2., 3.):
                with self.subTest(model=model, z=z):
                    spectrum = sky.spectrum(z, model, directory)
                    def integrate(order):
                        e, q = sky.quadrature(*spectrum, cuts, order=order)
                        q = 4*np.pi*q*atoms.cross_sections(e)
                        return q.sum(axis=1), (q*(e-atoms.THRESHOLD[:, None])*sky.EV).sum(axis=1)

                    value = integrate(8)
                    assert_allclose(value, integrate(16), rtol=1.e-10, atol=0.)
                    assert_allclose(value, sky.published(z, model, directory), rtol=.032, atol=0.)


if __name__ == "__main__":
    unittest.main()
