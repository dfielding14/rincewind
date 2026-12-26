"""Absolute powers, spherical projection and spectral windows for cloud emission."""

from dataclasses import replace
import io
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

from rincewind.clouds import Clouds, Exchange
from rincewind.emission import emission
from rincewind.observables import Units, snapshot


class Emission(unittest.TestCase):
    units = Units(2., 10., 1.e6)
    model = Clouds(0., 1., 4*np.pi/3*50., 1.)
    mass = .002

    def archive(self, a=1., b=4., model=None):
        # At T_h=25, T_c=1 and rho=2, the cloud density is 50.
        # R=1 and t_cool,mix=5 give xi=1 for |slip|=2.
        M = self.mass
        data = dict(edges=np.array([[a, b]]), q=np.array([[[2., 3., 50., 0.]]]),
                    cold_U=np.array([[[M, M, 3*M, 0., M/self.model.mass]]]),
                    t=np.array([.25]), cooling=np.array([[1., .03], [2., .06]]))
        data.update({"cloud_"+k: v for k, v in (model or self.model).metadata().items()})
        return data

    def observe(self, run, impact=(0., 8.), velocity=(-100., 100.), **options):
        return emission(run, impact, velocity, units=self.units, **options)

    def assert_budget(self, out):
        np.testing.assert_allclose(out["component_luminosity"].sum(axis=(1, 2))
                                   + out["outside_aperture"] + out["outside_velocity"],
                                   out["shell_luminosity"].sum(axis=1), rtol=3.e-14)
        self.assertTrue((out["luminosity"] >= 0.).all())

    def test_powers_and_top_hats(self):
        v = np.array([-35., -25., -20., -12., 0., 12., 20., 25., 35.])
        r = self.archive()
        out = self.observe(r, velocity=v, mix_fraction=.04, hot_fraction=.003,
                           cold_emissivity=1.e-25, mix_velocity=.5)
        # Gross growth and loss are equal. The interface radiates even at zero net growth.
        unit_power = 1.e6*1.98847e33*1.e18/(2*3.0856775814913673e21)
        volume = 4*np.pi/3*(4**3-1)
        L = np.array([.04*.24*self.mass*62*unit_power,
                      .003*volume*2**2*.75*unit_power,
                      1.e-25*self.mass/50.*self.units.length_cm**3])
        np.testing.assert_allclose(out["shell_luminosity"][:, 0], L, rtol=2.e-14)
        width = np.array([20., 30., 10.])[:, None]
        expected = L[:, None]*np.diff(np.clip(v/width, -1., 1.))/2
        np.testing.assert_allclose(out["component_luminosity"][:, 0], expected, rtol=2.e-14)
        np.testing.assert_allclose(out["spectrum"]*np.diff(v), expected.sum(axis=0))
        np.testing.assert_array_equal(out["outside_aperture"], 0.)
        np.testing.assert_array_equal(out["outside_velocity"], 0.)
        self.assert_budget(out)

    def test_limb_and_center_of_thin_shell(self):
        # Projected b/r=sqrt(3)/2 selects |v_los|=u/2.
        out = self.observe(self.archive(4.-1.e-9, 4.), [0., 4*np.sqrt(3), 8., 9.],
                           [-10., -5., 0., 5., 10.])
        np.testing.assert_allclose(out["luminosity"]/out["shell_luminosity"].sum(),
                                   [[.25, 0., 0., .25], [0., .25, .25, 0.], [0.]*4], atol=1.e-9)
        self.assert_budget(out)

    def test_annuli_brightness_dimming_and_static_profile(self):
        r = self.archive()
        r["cold_U"][0, 0, 1] = 0.
        b = np.array([.5, 1., 4., 7.])
        v = np.array([-3., 0., 1., 2.])
        outside = ((8**2-b*b)**1.5-np.maximum(2**2-b*b, 0.)**1.5)/(8**3-2**3)
        ring = -np.diff(outside)
        area = np.pi*np.diff((b*3.0856775814913673e21)**2)
        for sigma, bins in ((0., np.array([.5, .5, 0.])), (2., np.diff(ndtr(v/2.)))):
            out = self.observe(r, b, v, sigma_kms=sigma, redshift=1.)
            total = out["shell_luminosity"].sum()
            profile = total*ring/(4*np.pi*area*(180*3600/np.pi)**2*16.)
            np.testing.assert_allclose(out["profile"], profile, rtol=2.e-14)
            np.testing.assert_allclose(out["surface_brightness"], profile[:, None]*bins/np.diff(v))
            np.testing.assert_allclose(out["outside_aperture"][0]/total, 1-ring.sum())
            np.testing.assert_allclose(out["outside_velocity"][0]/total,
                                       ring.sum()*(1-bins.sum()), atol=1.e-15)
            self.assert_budget(out)

    def test_broadened_ring_against_independent_angle_integral(self):
        # At each angle integrate shell volume inside the annulus, then weight
        # by the probability of measuring a velocity in the requested channel.
        b = np.array([1., 5.])
        v = np.array([-11., -4., 2., 8.])
        mu_edges = [np.sqrt(1-(d/r)**2) for r in (2., 8.) for d in b if d < r]
        for sigma in (.01, 2., 25.):
            out = self.observe(self.archive(), b, v, sigma_kms=sigma)

            def integrand(mu, lo, hi):
                a, c = np.clip(b/np.sqrt(1-mu*mu), 2., 8.)
                return ((c**3-a**3)/(8.**3-2.**3)/2
                        * (ndtr((hi-10*mu)/sigma)-ndtr((lo-10*mu)/sigma)))

            points = mu_edges + [-x for x in mu_edges]
            points += [x/10 for x in np.r_[v-8*sigma, v, v+8*sigma] if abs(x) < 10.]
            expected = [quad(integrand, -1., 1., args=(lo, hi), points=points,
                             epsabs=1.e-12, epsrel=1.e-12)[0] for lo, hi in zip(v[:-1], v[1:])]
            np.testing.assert_allclose(out["luminosity"][0]/out["shell_luminosity"].sum(),
                                       expected, atol=2.e-12, rtol=0.)
            self.assert_budget(out)

    def test_callback_receives_saved_geometry_and_time(self):
        def law(s, model, cooling):
            return Exchange(grow=s.volume*s.time*s.position)

        model = replace(self.model, law=law)
        archive = io.BytesIO()
        np.savez(archive, **self.archive(model=model))
        archive.seek(0)
        with np.load(archive) as run:
            with self.assertRaisesRegex(ValueError, "callback"):
                self.observe(run)
            out = self.observe(run, model=model)
            # Integral of radius over the shell is pi*(b^4-a^4).
            expected = np.pi*(4**4-1)*.25*62*self.units.luminosity_erg_s
            np.testing.assert_allclose(out["shell_luminosity"][0, 0], expected)
            self.assert_budget(out)

    def test_shell_parameters_and_moving_edges(self):
        r = self.archive()
        r["q"] = np.tile(r["q"], (2, 2, 1))
        r["cold_U"] = np.tile(r["cold_U"], (2, 2, 1))
        r["cold_U"][1, 1, 1] *= -1
        r["edges"] = [[1., 2., 4.], [1., 3., 4.]]
        r["t"] = [0., .25]
        options = dict(impact=[0., 5., 8.], velocity=[-20., -1., 1., 20.],
                       mix_fraction=0., cold_emissivity=[1.e-25, 2.e-25],
                       sigma_kms=[[0., 0.], [0., 0.], [3., .5]])
        first = self.observe(r, frame=0, **options)
        last = self.observe(r, **options)
        # Moving the edge changes the radial profile. The integrated spectrum
        # depends only on shell power, speed magnitude and line width.
        self.assertLess(last["profile"][0], first["profile"][0])
        np.testing.assert_allclose(last["spectrum"], first["spectrum"], rtol=1.e-13)
        self.assert_budget(first)
        self.assert_budget(last)

    def test_empty_or_inactive(self):
        r = self.archive()
        r["cooling"] = np.empty((0, 2))
        np.testing.assert_array_equal(self.observe(r, hot_fraction=1.)["profile"], 0.)
        r["cold_U"][:] = 0.
        np.testing.assert_array_equal(self.observe(r, cold_emissivity=1.e-24)["spectrum"], 0.)
        out = self.observe(self.archive(), impact=(8., 9.))
        np.testing.assert_array_equal(out["luminosity"], 0.)
        self.assert_budget(out)

    def test_validation(self):
        for value in (0., -1., np.nan, np.inf):
            with self.assertRaises(ValueError):
                Units(value, 1., 1.)
        for options in (dict(mix_fraction=1.1), dict(hot_fraction=-.01), dict(sigma_kms=-1.),
                        dict(redshift=np.nan), dict(cold_emissivity=-1.), dict(mix_velocity=2.),
                        dict(impact=(-1., 1.)), dict(velocity=(10., 3.)), dict(velocity=(0., np.inf)),
                        dict(model=replace(self.model, temperature=2.))):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.observe(self.archive(), **options)
        with self.assertRaises(ValueError):
            snapshot({})
        r = self.archive()
        r["cold_U"][0, 0, 4] = 0.
        with self.assertRaisesRegex(ValueError, "count"):
            snapshot(r)
