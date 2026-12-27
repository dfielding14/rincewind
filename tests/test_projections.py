"""Cloud observables in flow tubes and overlapping velocity classes."""

import unittest

import numpy as np
from scipy.constants import m_p

from rincewind.absorption import SI_II_1260, absorption
from rincewind.clouds import Clouds, Sizes
from rincewind.emission import emission, shell_luminosity
from rincewind.geometry import Flared, Fluted, describe
from rincewind.inference import snapshot_rates
from rincewind.observables import Units, snapshot

UNITS = Units(2., 100., 1.e8)
RADII = np.array([.01, .005])


def frame(tube=None, edges=(1., 2.), mass=(.01, .01), speed=(1., -1.)):
    """One cell containing two sizes of unit-density clouds."""
    mass = np.asarray(mass)
    launch_mass = 4*np.pi/3*RADII**3
    C = np.column_stack((mass, mass*speed, mass*(.025+.5*np.square(speed)),
                         0.*mass, mass/launch_mass))[:, None, :]
    return dict(edges=[edges], q=[[[.01, 2., .01, 0.]]], cloud_temperature=.01,
                cold_U=[C.sum(axis=0)], cold_classes=[C], cloud_masses=launch_mass,
                cooling=np.array([[.01, .2], [1., .2]]), **describe(tube))


def observe(run, v=(-200., 0., 200.), ion_per_h=1.e-6, **options):
    return absorption(run, v, units=UNITS, ion_per_h=ion_per_h, line=SI_II_1260, **options)


class Projections(unittest.TestCase):
    def test_flared_axis_and_counterflows(self):
        tube = Flared(1., 2., omega=2.)
        run = frame(tube)
        # Integrate A = 2(4 + r²)/5 and r A on [1, 2].
        volume = .4*(4. + 7./3)
        center = .4*(6. + 15./4)/volume
        s = snapshot(run, cloud_class=1)
        np.testing.assert_allclose(s.position, center)
        np.testing.assert_allclose(s.volume, volume)
        np.testing.assert_allclose(s.radius, RADII[1])
        a = observe(run, view="axis", ion_per_h=[[1.e-6], [0.]])
        column = .75*UNITS.mass_g*.01/(1.e3*m_p*UNITS.length_cm**2*volume)
        np.testing.assert_allclose(a["nh"], 2*column)
        np.testing.assert_allclose(200*a["dnh_dv"], [column, column])
        np.testing.assert_allclose(200*a["dnion_dv"], [1.e-6*column, 0.])
        np.testing.assert_allclose(a["radius_kpc"], 1.5*UNITS.length_kpc)
        np.testing.assert_allclose(a["mean_hits"], (.01*.75/RADII).sum()/volume)

        # Net momentum vanishes. Only one class contributes to outward rates.
        area = .4*(4. + center**2)
        for angle in (1., 2.):
            rates = snapshot_rates(run, view="axis", units=UNITS, radius_kpc=1., omega=angle)
            force = area*.01/volume*UNITS.mass_g/UNITS.length_cm*UNITS.velocity_cms**2
            np.testing.assert_allclose(rates["local"]["pdot_dyn"], force)
            for k, value in rates["local"].items():
                np.testing.assert_allclose(rates["projected"][k]/value, angle/(area*UNITS.length_kpc))

        L = shell_luminosity(run, units=UNITS, mix_fraction=0., hot_fraction=1.)
        np.testing.assert_allclose(L[:, 0], [0., volume*.01**2*.2*UNITS.luminosity_erg_s, 0.])

    def test_saturated_disk_combines_classes_on_each_ray(self):
        # Each class supplies one expected encounter on the central ray.
        mass = (4*np.pi/3)*4*RADII/3
        run = frame(edges=(0., 1.), mass=mass, speed=(0., 0.))
        a = observe(run, [-1., 1.], ion_per_h=.01, source_radius_kpc=UNITS.length_kpc)
        # A chord of length z has probability density 2z and transmission exp(-2z).
        transmitted = (1.-3.*np.exp(-2.))/2.
        np.testing.assert_allclose(a["flux"], transmitted, rtol=1.e-8)
        np.testing.assert_allclose(a["covering"], 1.-transmitted)
        np.testing.assert_allclose(a["mean_hits"], 4./3)

    def test_two_emission_widths_and_one_diffuse_component(self):
        run = frame(speed=(.5, 1.))
        v = [-100., -50., 0., 50., 100.]
        options = dict(units=UNITS, mix_fraction=0., cold_emissivity=1.e-25, hot_fraction=1.)
        out = emission(run, [0., 4.], v, **options)
        L = shell_luminosity(run, **options)
        np.testing.assert_array_equal(L, out["shell_luminosity"])
        # Equal cold power in top hats of half-width 50 and 100 km/s.
        np.testing.assert_allclose(out["component_luminosity"][2, 0]/L[2, 0],
                                   [.125, .375, .375, .125])
        np.testing.assert_allclose(L[1, 0], 4*np.pi/3*7*.01**2*.2*UNITS.luminosity_erg_s)
        np.testing.assert_allclose(out["outside_velocity"], [0., .5*L[1, 0], 0.])

    def test_mixing_uses_each_class_rate_and_slip(self):
        run = frame(speed=(.5, -1.))
        model = Clouds(1., .5, Sizes(run["cloud_masses"], [.4, .6]), .01)
        run.update({"cloud_"+k: v for k, v in model.metadata().items()})
        # At chi=100 both sizes have xi<1. FB22 gives growth proportional
        # to M / sqrt(t_cool*t_mix) on this branch.
        slip = np.array([1.5, 3.])
        inv_mix = .1*slip/RADII
        inv_cool = (2./3.)*.2
        growth = 6*.01/10.*np.sqrt(inv_mix*inv_cool)
        power = growth*(2.5*.99 + .5*slip**2)*UNITS.luminosity_erg_s
        # Map the entire mixing power at cloud speeds of 50 and -100 km/s.
        out = emission(run, [0., 4.], [-100., -50., 50., 100.], units=UNITS)
        np.testing.assert_allclose(out["shell_luminosity"][0, 0], power.sum())
        np.testing.assert_allclose(out["luminosity"][0],
                                   [.25*power[1], power[0]+.5*power[1], .25*power[1]])

    def test_explicit_sphere_and_class_selection(self):
        run = frame(Fluted(1., 1., 2., .1))
        s = snapshot(run, cloud_class="all")
        self.assertIsNone(s.geometry)
        np.testing.assert_array_equal(s.vc[:, 0], [1., -1.])
        a = observe(run, impact_kpc=.5, background=True)
        b = observe(frame(), impact_kpc=.5, background=True)
        np.testing.assert_array_equal(a["flux"], b["flux"])
        for choice in (None, 2, -1):
            with self.assertRaisesRegex(ValueError, "cloud_class"):
                snapshot(run, cloud_class=choice)
        del run["cold_classes"]
        with self.assertRaisesRegex(ValueError, "cold_classes"):
            observe(run)

    def test_projections_require_geometry(self):
        for geometry in (Fluted(1., 1., 2., .1, omega=2.), Flared(1., 2.)):
            run = frame(geometry)
            with self.assertRaisesRegex(ValueError, "view='axis'"):
                observe(run)
            for options in (dict(impact_kpc=.1), dict(background=True), dict(source_radius_kpc=.1)):
                with self.assertRaisesRegex(ValueError, "pencil ray"):
                    observe(run, view="axis", **options)
            with self.assertRaisesRegex(ValueError, "view='axis'"):
                snapshot_rates(run, units=UNITS, radius_kpc=1.)
            with self.assertRaisesRegex(ValueError, "omega"):
                snapshot_rates(run, units=UNITS, radius_kpc=1., view="axis")
            with self.assertRaisesRegex(ValueError, "shell_luminosity"):
                emission(run, [0., 1.], [-1., 1.], units=UNITS)
