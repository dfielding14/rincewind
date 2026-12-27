"""Analytic absorption limits and projection of coupled wind snapshots."""

import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

from rincewind.absorption import SI_II_1260, SI_II_1526, Transition, absorption
from rincewind.clouds import Clouds
from rincewind.observables import Units
from rincewind.wind import simulate

UNITS = Units(length_kpc=2., velocity_kms=100., mass_msun=1.e8)
VEDGES = np.linspace(-200., 200., 401)


def wind(x=(0., 1.), v=0.):
    """Density-one spheres of radius 0.01 with one expected hit per unit path."""
    x = np.asarray(x)
    V = 4*np.pi/3*np.diff(x**3)
    q = np.tile([.01, 0., .01, 0.], (len(V), 1))
    q[:, 1] = v
    M = V*(4*.01/3)
    N = V/(np.pi*.01**2)
    C = np.column_stack((M, M*v, M*(.025+.5*q[:, 1]**2), M*0., N))
    return dict(t=[0.], edges=x[None, :], q=q[None, :, :], cold_U=C[None, :, :],
                cloud_temperature=.01)


def spectrum(run=None, edges=VEDGES, **kw):
    options = dict(line=SI_II_1260, ion_per_h=1.e-6, units=UNITS)
    return absorption(wind() if run is None else run, edges, **(options | kw))


class Absorption(unittest.TestCase):
    def test_thin_line_curve_of_growth_and_width(self):
        a = spectrum(wind(v=.4), ion_per_h=1.e-13, b_turb_kms=4., sigma_cl_kms=12.)
        column = .75*UNITS.mass_g*(.04/3)/(1.67262e-24*UNITS.length_cm**2)
        np.testing.assert_allclose(a["nh"], column, rtol=2.e-6)
        np.testing.assert_allclose(a["nion"], column*1.e-13, rtol=2.e-6)
        b2 = 4.**2 + 2*.01*100.**2*.62*1.00728/28.085
        np.testing.assert_allclose(a["b_kms"]**2, b2, rtol=2.e-6)
        h = a["dnh_dv"]*np.diff(VEDGES)
        np.testing.assert_allclose(h.sum(), a["nh"], rtol=1.e-12)
        self.assertAlmostEqual(np.average(a["velocity_kms"], weights=h), -40.)
        variance = np.average((a["velocity_kms"]+40.)**2, weights=h)
        # The variance from a histogram of a well-resolved Gaussian adds dv²/12.
        self.assertAlmostEqual(variance, b2/2 + 12.**2 + 1/12, delta=2.e-5)
        # W in Å = 8.85e-21 f (lambda in Å)^2 N_ion for a thin line.
        thin = 8.85282e-21*1.22*1260.42**2*a["nion"]
        np.testing.assert_allclose(a["ew_angstrom"], thin, rtol=1.e-5)
        depth = SI_II_1260.strength*a["dnion_dv"]
        np.testing.assert_allclose(1.-a["flux"], depth, atol=5.e-5*depth.max())

    def test_single_sphere_chords_and_thick_poisson_limit(self):
        for ratio in (1.e-8, 1.e-3):
            a = spectrum(edges=[-.00001, .00001], ion_per_h=ratio)
            self.assertAlmostEqual(a["mean_hits"], 1.)
            self.assertAlmostEqual(a["covering"], 1.-np.exp(-1.))
            t = SI_II_1260.strength*1.5*a["nion"]/(np.sqrt(np.pi)*a["b_kms"])
            transmitted = quad(lambda x: 2*x*np.exp(-t*x), 0., 1.)[0]
            self.assertAlmostEqual(a["flux"][0], np.exp(transmitted-1.), delta=2.e-7)
        self.assertAlmostEqual(a["flux"][0], 1.-a["covering"])

    def test_disk_transmission_and_area_outside_the_wind(self):
        central = spectrum()
        for scale in (1., 2.):
            a = spectrum(edges=[-1., 1.], ion_per_h=1.e-3,
                         source_radius_kpc=scale*UNITS.length_kpc)
            self.assertAlmostEqual(a["nh"]/central["nh"], (2/3)/scale**2)
            self.assertAlmostEqual(a["mean_hits"], (2/3)/scale**2)
            # Near-side chord z=sqrt(1-p²) has area weight 2z dz.
            expected = (1.-2.*(1.-2./np.e))/scale**2
            self.assertAlmostEqual(a["covering"], expected)
            self.assertAlmostEqual(a["flux"][0], 1.-expected)

    def test_impact_projection_and_background_symmetry(self):
        run = wind(x=(.8, 1.), v=.8)
        p = .6
        length = np.sqrt(1.-p*p)-np.sqrt(.8**2-p*p)
        front = spectrum(run, impact_kpc=p*UNITS.length_kpc)
        self.assertAlmostEqual(front["mean_hits"], length)
        center = np.average(front["velocity_kms"], weights=front["dnh_dv"])
        self.assertAlmostEqual(center, -80.*(1.-.8)/length, delta=1.e-4)
        both = spectrum(run, impact_kpc=p*UNITS.length_kpc, background=True)
        self.assertAlmostEqual(both["nh"]/front["nh"], 2.)
        np.testing.assert_allclose(both["dnh_dv"], both["dnh_dv"][::-1], rtol=1.e-10)
        np.testing.assert_allclose(both["flux"], both["flux"][::-1], atol=2.e-5)
        outside = spectrum(run, impact_kpc=2.)
        self.assertEqual(outside["nh"], 0.)
        np.testing.assert_array_equal(outside["flux"], 1.)

    def test_disk_resolves_fast_thin_shell(self):
        # Integrating over a hemisphere samples cos(theta) uniformly.
        # The column profile is a top hat on [-100,0] convolved with a Gaussian.
        a = spectrum(wind(x=(.97, 1.), v=1.), source_radius_kpc=UNITS.length_kpc)
        sigma = a["b_kms"]/np.sqrt(2.)

        def integral(x):
            z = x/sigma
            return x*ndtr(z) + sigma*np.exp(-.5*z*z)/np.sqrt(2*np.pi)

        expected = np.diff(integral(VEDGES+100.)-integral(VEDGES))/np.diff(VEDGES)
        np.testing.assert_allclose(100.*a["dnh_dv"]/a["nh"], expected, atol=3.e-5)

    def test_disk_area_integral_through_thin_shell_limb(self):
        # The disk-averaged path length is half the shell volume / disk area.
        inner = .9999
        run = wind(x=(inner, 1.))
        pencil = spectrum(run, edges=[-.1, .1])
        disk = spectrum(run, edges=[-.1, .1], source_radius_kpc=UNITS.length_kpc)
        ratio = (2/3)*(1.+inner+inner**2)
        for key in ("nh", "mean_hits", "dnh_dv"):
            np.testing.assert_allclose(disk[key]/pencil[key], ratio, rtol=1.e-9)

    def test_static_sphere_radial_moments(self):
        for p in (.001, .1, .99):
            a = spectrum(edges=[-30., 30.], impact_kpc=p*UNITS.length_kpc)
            z = np.sqrt(1.-p*p)
            mean = .5*(1.+p*p*np.arcsinh(z/p)/z)
            var = p*p+z*z/3-mean**2
            np.testing.assert_allclose(a["radius_kpc"]/UNITS.length_kpc, mean, rtol=1.e-7)
            np.testing.assert_allclose((a["radius_std_kpc"]/UNITS.length_kpc)**2,
                                       var, rtol=1.e-5)

    def test_breakup_changes_saturated_lines_at_fixed_mass(self):
        a = wind()
        b = wind()
        b["cold_U"][..., 4] *= 8  # Halve each radius, double total cross section.
        x, y = spectrum(a), spectrum(b)
        np.testing.assert_allclose(y["dnh_dv"], x["dnh_dv"])
        np.testing.assert_allclose(y["mean_hits"], 2*x["mean_hits"])
        np.testing.assert_allclose(y["covering"], 1-(1-x["covering"])**2)
        self.assertGreater(y["ew_angstrom"], x["ew_angstrom"])
        thin = [spectrum(run, ion_per_h=1.e-14)["ew_angstrom"] for run in (a, b)]
        np.testing.assert_allclose(*thin, rtol=1.e-6)

    def test_plateau_and_reversal_do_not_require_a_velocity_gradient(self):
        run = wind(x=(1., 2., 3., 4., 5.), v=[.5, .5, -.5, .5])
        a = spectrum(run, edges=[-100., 0., 120.], ion_per_h=[0., 0., 1.e-6, 0.])
        cols = a["dnh_dv"]*[100., 120.]
        np.testing.assert_allclose(cols/a["nh"], [.75, .25])
        np.testing.assert_allclose(a["dnion_dv"]*[100., 120.], [0., a["nion"]])
        means = [np.mean([1.5, 2.5, 4.5]), 3.5]
        np.testing.assert_allclose(a["radius_kpc"]/UNITS.length_kpc, means)
        np.testing.assert_allclose((a["radius_std_kpc"]/UNITS.length_kpc)**2,
                                   [np.var([1.5, 2.5, 4.5])+1/12, 1/12])
        self.assertEqual(a["flux"][0], 1.)
        self.assertLess(a["flux"][1], 1.)
        # Splitting the same broad, unresolved line into many bins preserves EW.
        b = spectrum(wind(x=(3., 4.), v=-.5))
        self.assertAlmostEqual(a["ew_angstrom"], b["ew_angstrom"])

    def test_dispersion_saturation_and_instrument(self):
        between = spectrum(sigma_cl_kms=10.)
        within = spectrum(b_turb_kms=np.sqrt(2.)*10.)
        np.testing.assert_allclose(between["dnion_dv"], within["dnion_dv"])
        self.assertGreater(within["ew_angstrom"], between["ew_angstrom"])
        self.assertGreater(between["flux"].min(), within["flux"].min())
        obs = spectrum(sigma_cl_kms=10., sigma_inst_kms=15.)
        self.assertGreater(obs["flux"].min(), between["flux"].min())
        self.assertAlmostEqual(obs["ew_angstrom"], between["ew_angstrom"])
        np.testing.assert_array_equal(obs["dnh_dv"], between["dnh_dv"])
        # Absorption just outside the window contributes after convolution.
        partial = spectrum(edges=[20., 60.], sigma_cl_kms=10., sigma_inst_kms=15.)
        self.assertAlmostEqual(partial["flux"][0], obs["flux"][220:260].mean(), delta=1.e-6)

    def test_moving_wind_and_empty_first_frame(self):
        run = simulate(rho0=.01, n=32, end=.006, frames=2, clouds=Clouds(.002, .3, 1.e-7, .0025))
        empty = spectrum(run, frame=0, source_radius_kpc=.1)
        self.assertEqual(empty["covering"], 0.)
        np.testing.assert_array_equal(empty["flux"], 1.)
        self.assertTrue(np.isnan(empty["radius_kpc"]).all())
        self.assertFalse(np.array_equal(run["edges"][0], run["edges"][-1]))
        a = spectrum(run, line=SI_II_1526)
        x, M = run["edges"][-1], run["cold_U"][-1, :, 0]
        direct = np.dot(M/(4*np.pi/3*np.diff(x**3)), np.diff(x))
        direct *= UNITS.mass_g*.75/(UNITS.length_cm**2*1.67262e-24)
        np.testing.assert_allclose(a["nh"], direct, rtol=2.e-6)
        self.assertGreater(a["ew_angstrom"], 0.)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            Transition(1200., -1., 2.)
        for params in (dict(ion_per_h=-.1), dict(ion_per_h=[1., 2.]), dict(sigma_cl_kms=-1.),
                       dict(edges=[1., 1.]), dict(source_radius_kpc=1., impact_kpc=1.),
                       dict(mu=np.nan), dict(X=2.), dict(samples_per_b=0), dict(ray_order=1.5)):
            with self.subTest(params=params), self.assertRaises(ValueError):
                spectrum(**params)
