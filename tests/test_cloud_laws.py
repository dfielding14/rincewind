"""Compare the optional mass-transfer laws with independent local estimates."""

from dataclasses import replace
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from rincewind.cloud_laws import Dutta25, NG24Loss
from rincewind.clouds import Clouds, rates
from rincewind.multiphase import exchange, population
from rincewind.physics import GAMMA, Cooling
from rincewind.radial import volumes


def shells(radius, slip):
    """Use T_c=1, T_h=25, rho_c=50 and a stationary cloud population."""
    q = np.tile([2., 0., 50., 1.], (len(radius), 1))
    q[:, 1] = slip
    C = np.zeros((len(radius), 5))
    C[:, 4] = .25*np.arange(1, 1+len(radius))
    C[:, 0] = C[:, 4]*(4*np.pi/3)*50.*np.asarray(radius)**3
    return q, C


class CloudLaws(unittest.TestCase):
    model = Clouds(0., 0., 1., 1.)
    cooling = Cooling.power_law(.03, 1., 1.)

    def test_dutta_shear_and_floor(self):
        radius = np.array([1., 1., 12., 100., 1.])
        slip = np.array([0., -2., 20., 8., 1.e-220])
        q, C = shells(radius, slip)
        base = rates(q, C, self.model, self.cooling)
        for law in (Dutta25(), Dutta25(f_sat=.075, length=.5, isobaric=False)):
            model = replace(self.model, law=law)
            r = jax.jit(lambda q, C: rates(q, C, model, self.cooling))(q, C)
            # At constant pressure the cooling time scales as T for Lambda ~ T.
            tcold = GAMMA if law.isobaric else 1.
            tmix = 5*tcold
            cs = np.sqrt(GAMMA)
            floor = law.f_sat*cs*((law.length or radius)/(cs*tcold))**.25
            turb = model.f_turb*abs(slip)
            xi = radius/(np.where(turb > 0., turb, 1.)*tmix)
            shear = turb*xi**np.where(xi < 1., .5, .25)
            area = C[:, 4]*4*np.pi*radius**2*model.f_cool*np.sqrt(25.)
            np.testing.assert_allclose(r.grow, 2.*area*np.maximum(shear, floor))
            np.testing.assert_allclose(r[1:], base[1:])
            self.assertGreater(r.grow[0], 0.)

    def test_floor_needs_cooling_and_clouds(self):
        q, C = shells([1.]*4, [0., 2., 2., 0.])
        q[2, 2] = 2.  # Equal temperatures.
        C[3, :] = 0.  # No clouds.
        model = replace(self.model, law="dutta25")
        for table in (None, Cooling.power_law(.03, 1., 5.)):
            r = rates(q, C, model, table)
            np.testing.assert_array_equal(r.grow, 0.)
            self.assertGreater(r.loss[1], 0.)
        # A table starting above Tc has no cold-side data. Shear still works.
        r = rates(q, C, model, Cooling.power_law(.03, 1., 1.1))
        self.assertEqual(r.grow[0], 0.)
        self.assertGreater(r.grow[1], 0.)
        r = rates(q, C, model, self.cooling)
        np.testing.assert_array_equal(np.asarray(r[:3])[:, 2:], 0.)
        below = replace(model, temperature=np.nextafter(self.cooling.cutoff, 0.))
        np.testing.assert_allclose(rates(q, C, below, self.cooling).grow, r.grow)
        no_floor = replace(model, law=Dutta25(f_sat=0., isobaric=False))
        np.testing.assert_array_equal(rates(q, C, no_floor, self.cooling),
                                      rates(q, C, self.model, self.cooling))

    def test_ng24_replaces_stripping(self):
        mach = np.array([0., -.1, 1., 5.])
        slip = mach*np.sqrt(25.*GAMMA)
        q, C = shells(np.ones_like(mach), slip)
        base = rates(q, C, self.model, self.cooling)
        for a in (2., 4.):
            model = replace(self.model, law=NG24Loss(a=a))
            r = rates(q, C, model, self.cooling)
            np.testing.assert_allclose(r.loss, C[:, 0]*abs(slip)/(a*5*np.sqrt(1+abs(mach))))
            np.testing.assert_array_equal(r.grow, base.grow)
            np.testing.assert_array_equal(r.drag, base.drag)

    def test_net_control_preserves_instantaneous_mass_change(self):
        q, C = shells([.25, 1., 16.], [2., -2., 2.])
        base = rates(q, C, self.model, self.cooling)
        r = rates(q, C, replace(self.model, law="fb22-net"), self.cooling)
        np.testing.assert_array_equal(r.grow-r.loss, base.grow-base.loss)
        np.testing.assert_array_equal(r.grow*r.loss, 0.)
        np.testing.assert_array_equal(r.drag, base.drag)
        self.assertGreater(r.loss[0], 0.)
        self.assertGreater(r.grow[2], 0.)
        # At xi = 1 the control loses the two finite, balanced transfers.
        self.assertGreater(base.grow[1], 0.)
        np.testing.assert_allclose([r.loss[1], r.grow[1]], 0., atol=1.e-12)

    def test_comoving_exchange_carries_enthalpy_and_tracer(self):
        x = jnp.array([1., 1.1])
        V = volumes(x)
        gravity = (0., 10.)
        model = replace(self.model, law="dutta25")
        U = V[:, None]*jnp.array([2., 0., 50./(GAMMA-1), 2.])
        C = population(.2*V, 0., x, gravity, model)
        h, c, tally, peak = exchange(U, C, x, .001, gravity, model, self.cooling)
        self.assertGreater(tally.cloud_grown, 0.)
        self.assertGreater(tally.mix_radiated, 0.)
        self.assertLess(peak, model.step_fraction)
        np.testing.assert_allclose(c[0, 3], tally.cloud_grown)
        np.testing.assert_allclose((h-U + (c-C)[:, :4]).sum(0),
                                   [0., 0., -tally.mix_radiated, 0.], atol=2.e-14)

    def test_law_parameters(self):
        for value in (-1., np.inf, np.nan):
            for name in ("f_sat", "length"):
                with self.assertRaisesRegex(ValueError, name):
                    Dutta25(**{name: value})
        for value in (0., -1., np.inf, np.nan):
            with self.assertRaisesRegex(ValueError, "positive"):
                NG24Loss(a=value)
        with self.assertRaisesRegex(ValueError, "isobaric"):
            Dutta25(isobaric="false")
