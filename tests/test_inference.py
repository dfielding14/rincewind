"""Blue-wing measurements and instantaneous versus inferred outflow rates."""

import unittest

import numpy as np
from scipy.special import ndtr

from rincewind.absorption import SI_II_1260, absorption
from rincewind.inference import profile_summary, snapshot_rates, thin_shell_rates
from rincewind.observables import Units

UNITS = Units(2., 100., 1.e8)


def shells(edges, mass, speed=1.):
    """One frame with prescribed shell-integrated cloud mass and bulk speed."""
    mass = np.asarray(mass)
    q = np.tile([.1, 0., .01, 0.], (len(mass), 1))
    C = np.column_stack((mass, mass*speed, mass*(.025+.5*np.square(speed)),
                         mass*0., mass*1.e6))
    return dict(edges=[edges], q=[q], cold_U=[C], cloud_temperature=.01)


class Profile(unittest.TestCase):
    def test_gaussian(self):
        edges = np.linspace(-600., 300., 901)
        y = 1.e20*np.diff(ndtr((edges+150.)/75.))/np.diff(edges)
        s = profile_summary(edges, y)
        self.assertAlmostEqual(s["nh_blue"]/1.e20, ndtr(2.))
        self.assertEqual(s["mode_kms"], -150.)
        self.assertAlmostEqual(s["hwhm_kms"], 75.*np.sqrt(2*np.log(2.)), delta=.005)
        self.assertEqual(s["n_modes"], 1)
        self.assertFalse(s["mode_at_edge"])

    def test_nonuniform_bins_and_systemic_cut(self):
        # Use density for the mode even when a lower, wider bin contains more H.
        s = profile_summary([-18., -6., -2., 1., 2.], [2., 5., 3., 10.])
        self.assertEqual(s["nh_blue"], 50.)
        self.assertEqual(s["mode_kms"], -4.)
        self.assertAlmostEqual(s["hwhm_kms"], 8.*(5.-2.5)/(5.-2.))
        s = profile_summary([-6., -2., 2.], [0., 1.])
        self.assertEqual(s["mode_kms"], -1.)
        self.assertEqual(s["hwhm_kms"], 1.5)
        self.assertTrue(s["mode_at_edge"])

    def test_disconnected_and_tied_peaks(self):
        edges = np.arange(-7., 1.)
        s = profile_summary(edges, [0., 3., 0., 4., 4., 3., 3.5])
        self.assertEqual((s["n_peaks"], s["n_modes"], s["n_halfmax"]), (3, 1, 2))
        self.assertEqual(s["mode_kms"], -3.)
        self.assertEqual(s["hwhm_kms"], 1.)
        tied = profile_summary(edges, [0., 4., 0., 4., 4., 3., 3.5])
        self.assertEqual(tied["n_modes"], 2)
        self.assertTrue(np.isnan(tied["mode_kms"]))
        self.assertTrue(np.isnan(tied["hwhm_kms"]))

    def test_truncated_and_empty(self):
        s = profile_summary([-3., -2., -1., 0.], [.9, 1., 0.])
        self.assertEqual(s["mode_kms"], -1.5)
        self.assertTrue(s["blue_truncated"])
        self.assertTrue(np.isnan(s["hwhm_kms"]))
        for edges, y in [([0., 1.], [1.]), ([-1., 1.], [0.])]:
            empty = profile_summary(edges, y)
            self.assertEqual(empty["nh_blue"], 0.)
            self.assertEqual(empty["n_peaks"], 0)
            self.assertTrue(np.isnan(empty["mode_kms"]))
            self.assertTrue(np.isnan(empty["hwhm_kms"]))
            self.assertFalse(any(thin_shell_rates(edges, y, radius_kpc=1.).values()))


class Rates(unittest.TestCase):
    def test_top_hat_moments(self):
        # Blue speed uniform on [0, 100] km/s, total blue column 10^20 cm^-2.
        options = dict(radius_kpc=2., omega=np.pi, X=.5)
        q = thin_shell_rates([-100., -22., 10., 15.], [1.e18, 1.e18, 1.e30], **options)
        prefactor = np.pi*2.*3.08568e21*1.67262e-24/.5*1.e20
        np.testing.assert_allclose(
            [q["mdot_msun_yr"], q["pdot_dyn"], q["edot_erg_s"]],
            prefactor*np.array([1.e7/2.*31557600/1.98847e33, 1.e14/3., 1.e21/8.]),
            rtol=3.e-6)

    def test_constant_flux_finite_domain(self):
        # Exact shell masses for rho = 1/(4 pi r²) and u = 1 in code units.
        u = UNITS.velocity_cms
        mass_rate = UNITS.mass_g*u/UNITS.length_cm
        true = dict(mdot_msun_yr=UNITS.mass_msun*u/UNITS.length_cm*31557600.,
                    pdot_dyn=mass_rate*u, edot_erg_s=.5*mass_rate*u*u)
        for n in (8, 64):
            x = np.geomspace(1., 4., n+1)
            s = snapshot_rates(shells(x, np.diff(x)), units=UNITS, radius_kpc=2.)
            # The finite outer radius contributes 1 - Rin/Rout. Replacing
            # r^-2 by its volume average within each shell adds a known factor.
            ratio = 4.**(1./n)
            correction = 3*ratio/(1+ratio+ratio**2)
            for k, value in true.items():
                self.assertAlmostEqual(s["projected"][k]/value, .75*correction, places=12)
                np.testing.assert_allclose(s["local"][k]/value, 1., rtol=1./n**2)

    def test_detached_pulse_and_infall(self):
        run = shells([0., 1., 2., 3., 5.], [0., 0., 1., 100.], [0., 0., 1., -2.])
        s = snapshot_rates(run, units=UNITS, radius_kpc=1., omega=2*np.pi)
        for k, q in s["local"].items():
            np.testing.assert_array_equal(q[[0, 1, 3]], 0.)
            self.assertGreater(q[2], 0.)
            self.assertAlmostEqual(s["projected"][k]/q[2], 1.*2./s["radius_kpc"][2]**2)
        full = snapshot_rates(run, units=UNITS, radius_kpc=1.)
        self.assertEqual(full["projected"]["pdot_dyn"], 2*s["projected"]["pdot_dyn"])

    def test_gaussian_dispersion_bias(self):
        run = shells([1., 2.], [1.])
        edges = np.linspace(-200., 0., 2001)
        a = absorption(run, edges, units=UNITS, line=SI_II_1260, ion_per_h=1.e-6,
                       sigma_cl_kms=10.)
        rates = thin_shell_rates(edges, a["dnh_dv"], radius_kpc=1.)
        bulk = snapshot_rates(run, units=UNITS, radius_kpc=1.)["projected"]
        variance = 10.**2+a["b_kms"]**2/2.
        for k, factor in [("mdot_msun_yr", 0), ("pdot_dyn", 1), ("edot_erg_s", 3)]:
            self.assertAlmostEqual(rates[k]/bulk[k], 1.+factor*variance/100.**2, delta=1.e-6)

    def test_invalid_inputs(self):
        for edges, y in [([0., 0.], [1.]), ([-1., 0.], [1., 1.]),
                         ([-1., 0.], [np.nan]), ([-1., 0.], [-1.])]:
            with self.assertRaises(ValueError):
                profile_summary(edges, y)
        for kw in [dict(X=0.), dict(omega=13.), dict(radius_kpc=np.nan)]:
            with self.assertRaises(ValueError):
                thin_shell_rates([-1., 0.], [1.], **(dict(radius_kpc=1.) | kw))
