"""Cloud-size rescaling of exchange, number sources and Poisson transmission."""

from dataclasses import replace
import unittest

import numpy as np

from rincewind.absorption import SI_II_1260, absorption
from rincewind.cloud_laws import Dutta25, NG24Loss
from rincewind.clouds import Clouds, coupled_rates
from rincewind.observables import Units
from rincewind.physics import Cooling
from rincewind.population import BreakupCoagulation


class CloudSimilarity(unittest.TestCase):
    def test_same_units_for_line_and_continuum(self):
        units = Units(.5, 100., 1.e7)
        cgs = units.to_radiation(X=1/1.4, mu=.61)
        self.assertAlmostEqual(cgs.helium, .1)
        np.testing.assert_allclose(cgs.energy/cgs.time, units.luminosity_erg_s)
        with self.assertRaises(ValueError):
            units.to_radiation(X=0.)

    def test_rates_and_number_sources(self):
        a = 1.75
        # Both sides of xi = 1, both slip signs, and a comoving cloud.
        q = np.tile([2., 0., 50., 1.], (3, 1))
        q[:, 1] = [2., -4., 0.]
        C = np.zeros((3, 5))
        C[:, 4] = [1., .125, 2.]
        C[:, 0] = C[:, 4]*(4*np.pi/3)*50*np.array([.25, 6., 1.])**3
        scaled = C.copy()
        scaled[:, 4] /= a**3
        pop = BreakupCoagulation(fragment_efficiency=.3, collision_speed=.08)
        rescaled_pop = replace(pop, fragment_efficiency=a*pop.fragment_efficiency,
                               collision_speed=a*pop.collision_speed)
        cooling = Cooling.power_law(.03, 1., 1.)
        for law, other in (
            ("fb22", "fb22"), ("fb22-net", "fb22-net"),
            (NG24Loss(), NG24Loss(a=2/a)),
            (Dutta25(), Dutta25(f_sat=.19*a**.75)),
            (Dutta25(length=.5), Dutta25(length=.5, f_sat=.19*a)),
        ):
            with self.subTest(law=law):
                base = Clouds(0., 0., 1., 1., law=law, population=pop)
                model = replace(base, mass=a**3*base.mass, f_turb=a*base.f_turb,
                                c_drag=a*base.c_drag, law=other, population=rescaled_pop)
                first, counts = coupled_rates(q, C, base, cooling, volume=np.full(3, 1.e5))
                second, updated = coupled_rates(q, scaled, model, cooling, volume=np.full(3, 1.e5))
                self.assertLess(first.xi[0], 1.)
                self.assertGreater(first.xi[1], 1.)
                expected = first._replace(radius=a*first.radius, tcc=a*first.tcc)
                np.testing.assert_allclose(second, expected, rtol=2.e-14)
                np.testing.assert_allclose(updated[:2], np.asarray(counts[:2])/a**3, rtol=2.e-14)
                np.testing.assert_allclose(updated.frequency, counts.frequency, rtol=2.e-14)

    def test_extended_source_line_bounds(self):
        # A wind shell around a uniform continuum disk inside its inner edge.
        a = 1.75
        x = np.array([[.8, 1.]])
        volume = (4*np.pi/3)*np.diff(x**3)[0, 0]
        mass = .02*volume  # internal density 1, filling fraction 0.02
        count = mass/((4*np.pi/3)*.005**3)
        run = dict(edges=x, q=np.array([[[.01, 0., .01, 0.]]]),
                   cold_U=np.array([[[mass, .4*mass, .105*mass, 0., count]]]),
                   cloud_temperature=.01)
        larger = dict(run, cold_U=run["cold_U"].copy())
        larger["cold_U"][..., 4] /= a**3
        ratio = 1.e-5
        opts = dict(units=Units(1., 100., 1.e8), line=SI_II_1260,
                    b_turb_kms=8., sigma_cl_kms=12., sigma_inst_kms=10.)
        edges = np.linspace(-120., 80., 41)

        def line(state, abundance=ratio, source=.8):
            return absorption(state, edges, source_radius_kpc=source,
                              ion_per_h=abundance, **opts)

        pencil, disk, scaled = line(run, source=0.), line(run), line(larger)
        # Disk-averaged chord length for this shell, with source radius = .8.
        path = 2*(1.-(1.-.8**2)**1.5-.8**3)/(3*.8**2)
        np.testing.assert_allclose(disk["mean_hits"]/pencil["mean_hits"], path/.2, rtol=1.e-7)
        self.assertLess(disk["mean_hits"], 2*pencil["mean_hits"])
        for key in ("nh", "nion", "dnh_dv", "dnion_dv", "radius_kpc", "radius_std_kpc"):
            np.testing.assert_allclose(scaled[key], disk[key], rtol=1.e-13)
        np.testing.assert_allclose(a*scaled["mean_hits"], disk["mean_hits"], rtol=1.e-13)
        self.assertLess(scaled["covering"], -np.expm1(-disk["mean_hits"]/a))
        self.assertLess(1.-scaled["flux"].min(), scaled["covering"])
        self.assertLess(scaled["ew_angstrom"], disk["ew_angstrom"])
        # F_a(tau) = F_1(a tau)^(1/a) for each ray and velocity.
        # Jensen gives an upper bound after disk, LSF and velocity-bin averaging.
        upper = line(run, abundance=a*ratio)["flux"]**(1/a)
        self.assertTrue(np.all(scaled["flux"] >= disk["flux"]-1.e-13))
        self.assertTrue(np.all(scaled["flux"] <= upper+1.e-13))


if __name__ == "__main__":
    unittest.main()
