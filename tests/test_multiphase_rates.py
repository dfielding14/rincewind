"""Independent checks of Fielding & Bryan (2022), equations 21 and 29–36."""

from dataclasses import replace
import unittest

import jax
import numpy as np

from rincewind.clouds import Clouds, rates
from rincewind.physics import GAMMA, Cooling
from rincewind.riemann import conserved, primitive


class CloudRates(unittest.TestCase):
    model = Clouds(0., 0., 1., 1.)
    cooling = Cooling.power_law(.03, 1., 1.)

    def test_both_exponents_and_signed_force(self):
        # rho=2, T=25, Tmix=5, rho_mix=10, Lambda_mix=0.15, tcool=5.
        # f_turb |slip| tcool = 1, so xi numerically equals the radius.
        radius = np.array([.25, 1., 16., 1.])
        count = np.array([1., .25, 4., .5])
        M = count*(4*np.pi/3)*50*radius**3
        slip = np.array([2., 2., 2., -2.])
        q = np.tile([2., 3., 50., 1.], (4, 1))
        C = np.column_stack((M, (3-slip)*M, M, M, count))
        r = jax.jit(lambda q, C: rates(q, C, self.model, self.cooling))(q, C)
        np.testing.assert_allclose(r.radius, radius)
        np.testing.assert_allclose(r.chi, 25.)
        np.testing.assert_allclose(r.tcool, 5.)
        np.testing.assert_allclose(r.tcc, 5*radius/2)
        np.testing.assert_allclose(r.xi, radius)
        loss = .6*M/(5*radius/2)
        np.testing.assert_allclose(r.loss, loss)
        np.testing.assert_allclose(r.grow, loss*[.5, 1., 2., 1.])
        np.testing.assert_allclose(r.drag, count*.5*.5*2*np.pi*radius**2*slip*abs(slip))

    def test_no_exchange_without_two_distinct_phases_and_slip(self):
        q = np.tile([2., 3., 50., 1.], (5, 1))
        C = np.tile([1., 0., 1., 0., 1.], (5, 1))
        C[0, 0] = C[1, 4] = 0.
        q[2:4, 2] = [2., 1.]
        C[4, 1] = 3.
        r = rates(q, C, self.model, self.cooling)
        np.testing.assert_array_equal(np.array(r[:3]), 0.)
        np.testing.assert_array_equal(r.radius[:2], 0.)
        np.testing.assert_array_equal(r.tcc, np.inf)
        self.assertFalse(np.isnan(r).any())

    def test_nearly_comoving_limit(self):
        q = np.array([[2., 1.e-220, 50., 1.], [2., 16.e-220, 50., 1.]])
        C = np.tile([1., 0., 1., 0., 1.], (2, 1))
        r = rates(q, C, self.model, self.cooling)
        self.assertTrue(np.isfinite(r).all())
        # In rapid cooling at fixed radius the growth rate scales as |slip|^(3/4).
        self.assertGreater(r.grow[0], 0.)
        np.testing.assert_allclose(r.grow[1]/r.grow[0], 8.)

    def test_roundoff_at_temperature_thresholds(self):
        model = replace(self.model, temperature=.0025)
        cooling = Cooling.power_law(.03, 0., .005)
        # Nonzero slip and T_hot=T_c, then T_mix at and just above the cutoff.
        q = np.array([[1., 1., T] for T in (.0025, .01, .01*(1.+1.e-8))])
        recovered = primitive(conserved(q, GAMMA), GAMMA)
        C = np.tile([1., 0., 1., 0., 1.], (3, 1))
        r = rates(np.column_stack((recovered, np.zeros(3))), C, model, cooling)
        np.testing.assert_array_equal(np.array(r[:3])[:, 0], 0.)
        self.assertEqual(r.grow[1], 0.)
        self.assertGreater(r.loss[1], 0.)
        self.assertGreater(r.drag[1], 0.)
        self.assertGreater(r.grow[2], 0.)

    def test_cutoff_and_independent_channels(self):
        q = np.array([[2., 3., 50., 1.]])
        C = np.array([[1., 0., 1., 0., 1.]])
        full = rates(q, C, self.model, self.cooling)
        for table in (None, Cooling.power_law(.03, 1., 5.), Cooling.power_law(.03, 1., 6.)):
            r = rates(q, C, self.model, table)
            np.testing.assert_array_equal(r.grow, 0.)
            np.testing.assert_array_equal(r.xi, 0.)
            np.testing.assert_array_equal(r.tcool, np.inf)
            np.testing.assert_array_equal(r[1:3], full[1:3])
        for args, scale in ((dict(f_turb=0), [0, 0, 1]),
                            (dict(f_cool=0, c_drag=0), [0, 1, 0]),
                            (dict(f_turb=0, c_drag=0), [0, 0, 0]),
                            (dict(f_mix=0, f_cool=4), [2, 0, 1]),
                            (dict(f_mix=1/3, f_cool=1/3), [1/6, 1/6, 1])):  # Preprint
            r = rates(q, C, replace(self.model, **args), self.cooling)
            np.testing.assert_allclose(r[:3], np.asarray(full[:3])*np.array(scale)[:, None])

    def test_configuration(self):
        for key in vars(self.model):
            invalid = [-1., np.nan, np.inf]
            if key in ("mass", "temperature", "step_fraction", "destroy_fraction", "launch_inner"):
                invalid.append(0.)
            if key in ("step_fraction", "destroy_fraction"):
                invalid.append(.51)
            if key == "launch_outer":
                invalid.extend([.5, 1.])
            for value in invalid:
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    replace(self.model, **{key: value})
