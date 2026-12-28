"""Photon budgets and independent checks on molecular self-shielding."""
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad

from rincewind.radhydro import lyman_werner as lw
from rincewind.radiation.clouds import sphere_weights


class LymanWernerTests(unittest.TestCase):
    def test_thin_sphere(self):
        m, c, t = lw.competition([0., 1.e8], [0., 1.e-10])
        assert_allclose([m[0], c[0], t[0]], [0., 0., 1.])
        # The mean chord is two thirds of the diameter.
        assert_allclose(m[1]*lw.YIELD*lw.DRAINE_FLUX, (2/3)*1.e8*lw.DRAINE_RATE)
        assert_allclose(c[1], (2/3)*1.e-10)

    def test_chord_average(self):
        tau = np.array([.1, 1., 10., 1.e6])
        expected = 2*(1 - (1 + tau)*np.exp(-tau))/tau**2
        m, c, t = lw.competition(0., tau)
        assert_allclose(m, 0.)
        assert_allclose(t, expected, rtol=1.e-12)
        assert_allclose(c, 1 - expected, rtol=1.e-12)

    def test_internal_emission(self):
        tau = np.array([0., 1.e-10, .2, 1., 10., 1.e6])
        escape, path = sphere_weights(tau)
        m, c, t = lw.competition(0., tau, internal=True)
        assert_allclose(m, 0.)
        assert_allclose(c, tau*path, rtol=1.e-12)
        assert_allclose(t, escape, rtol=1.e-12)

        # Mean exposure to outside light equals escape from the volume.
        N = np.geomspace(1.e8, 1.e23, 16)[:, None]
        outside = lw.competition(N, tau)
        m, c, t = lw.competition(N, tau, internal=True)
        assert_allclose(m[0, 0]*lw.YIELD*lw.DRAINE_FLUX, (3/8)*1.e8*lw.DRAINE_RATE)
        assert_allclose(t*tau, 1.5*outside[1], rtol=1.e-11)
        assert_allclose(m + c + t, 1., rtol=5.e-16)

    def test_competing_absorbers(self):
        N, tau = 1.e21, 2.
        sigma = lw.DRAINE_RATE/(lw.DRAINE_FLUX*lw.YIELD)

        def line(u):
            x = N*u/5.e14
            s = np.sqrt(1 + x)
            return .965/(1 + x/2)**2 + .035*np.exp(-.00085*s)/s

        def average(weight):
            integral, _ = quad(lambda u: weight(u)*line(u), 0., 1.,
                               points=np.geomspace(1.e-10, .1, 10), epsabs=1.e-16)
            return N*sigma*integral/line(0.)

        def through(u):
            # Continuum-only transmission along chords longer than u.
            return 2*((1 + tau*u)*np.exp(-tau*u) - (1 + tau)*np.exp(-tau))/tau**2

        molecules = average(lambda u: (1 - u*u)*np.exp(-tau*u))
        escape = through(0.) - average(through)
        m, c, t = lw.competition(N, tau)
        assert_allclose([m, c, t], [molecules, 1 - molecules - escape, escape],
                        rtol=1.e-10)
        self.assertGreater(m + lw.competition(0., tau)[1], 1.)

    def test_thick_molecular_cloud(self):
        # At fixed dust per H nucleus, each long chord approaches a thick slab.
        # Compare the integrated shielding G to numerical line transfer in
        # Sternberg et al. (2014), eq. 41 and §3.1.3, https://arxiv.org/pdf/1404.5042#page=18
        sigma = 1.9e-21*np.array([10., 1., .1, .01])
        m, _, _ = lw.competition(1.e25, 2.e25*sigma)
        G = sigma*m*lw.YIELD*lw.DRAINE_FLUX/lw.DRAINE_RATE
        assert_allclose(G, [1.3e-4, 2.8e-5, 5.4e-6, 7.1e-7], rtol=.2)

    def test_budget_and_saturation(self):
        N = np.geomspace(1.e8, 1.e26, 19)[:, None]
        tau = np.r_[0., np.geomspace(1.e-9, 1.e6, 16)]
        m, c, t = lw.competition(N, tau)
        self.assertTrue(np.all(np.array([m, c, t]) >= 0))
        self.assertTrue(np.all(np.diff(m, axis=0) >= -1.e-10))
        assert_allclose(m + c + t, 1., rtol=5.e-16)
        assert_allclose(m[-1, 0], .98319194, rtol=1.e-8)

    def test_subgroups_recover_slab_shielding(self):
        w, sigma = lw.subgroups()
        self.assertTrue(np.all(w > 0) and np.all(sigma >= 0))
        assert_allclose(w.sum(), 1., rtol=5.e-16)
        thin = lw.DRAINE_RATE/(lw.YIELD*lw.DRAINE_FLUX)
        assert_allclose(w @ sigma, thin, rtol=5.e-16)
        N = np.geomspace(1.e8, 1.e26, 301)
        transmitted = np.exp(-N[:, None]*sigma)
        rate = transmitted @ (w*sigma)/thin
        assert_allclose(rate, lw.shielding(N), rtol=2.e-4, atol=1.e-8)
        through = 1 - thin*N*lw.shielding(0., step=N)
        assert_allclose(transmitted @ w, through, rtol=2.e-4)

    def test_subgroups_share_external_and_internal_light_with_dust(self):
        w, sigma = lw.subgroups()
        N = np.geomspace(1.e8, 1.e26, 37)[:, None]
        tau = np.r_[0., np.geomspace(1.e-9, 1.e6, 31)]
        lines, dust = N[..., None]*sigma, tau[:, None]
        eta, path = sphere_weights(lines+dust)
        for internal, exposure in [(False, 2*eta/3), (True, path)]:
            m = (lines*exposure) @ w
            c = (dust*exposure) @ w
            expected = lw.competition(N, tau, internal=internal)
            assert_allclose([m, c, 1-m-c], expected, rtol=2.e-4, atol=1.e-14)

    def test_domain(self):
        for args in ((-1, 1), (1, -1), (np.inf, 0), (0, np.nan), (1, 1, [0, 2])):
            with self.assertRaises(ValueError):
                lw.competition(*args)
        self.assertGreater(lw.competition(1.e16, 0, 4)[0], 0.)
        with self.assertRaisesRegex(ValueError, "transmission"):
            lw.competition(1.e24, 100., 4.)
