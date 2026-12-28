"""Independent estimates for binary splits, geometric encounters and shocks."""

from dataclasses import replace
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from rincewind.cloud_laws import TurbulentInterface
from rincewind.clouds import Clouds, Sizes, local
from rincewind.physics import GAMMA, Cooling
from rincewind.population import Sectional


class PairLaw(unittest.TestCase):
    # T = (1, 4), P = 64, R = (1, 3). The speed gives Mach 2 shocks on both sides.
    speed = 1.125*3*np.sqrt(GAMMA)
    masses = (64*4*np.pi/3, 16*4*np.pi/3*27)
    model = Clouds(0., 0., Sizes(masses, (.5, .5)), 1., destroy_fraction=.25)

    @classmethod
    def setUpClass(cls):
        q = np.tile([1., 0., 64.], (4, 1))
        q[3, 0] = 64.  # The ambient gas is no hotter than either class.
        m, big = cls.masses
        c = np.tile([m, 0., 0., 0., 1.], (4, 1))
        c[1, 0] *= .5  # Exactly twice the daughter mass floor.
        c[2] = 0.
        d = np.tile([big, big*cls.speed, 0., 0., 1.], (4, 1))
        cls.s = local(q, np.stack((c, d)), cls.model, None, temperature=np.array([[1.], [4.]]))

    def test_crushing_and_floor(self):
        rule = Sectional(fragment_efficiency=.2)
        s = self.s._replace(sigma=jnp.full_like(self.s.mass, 1.2))
        split, pair = rule(s, self.model, None)
        np.testing.assert_allclose(split[0], [.2*.5*2/8, 0., 0., 0.])
        taper = 1. - .5*self.masses[0]/self.masses[1]
        rate = .2*taper*np.hypot(self.speed, 2.)/(3*4.)
        np.testing.assert_allclose(split[1], [rate, rate, rate, 0.])
        np.testing.assert_array_equal(pair, 0.)
        split, _ = rule(self.s, self.model, None)
        np.testing.assert_array_equal(split[0], 0.)
        model = replace(self.model, law=TurbulentInterface(mach=.1, efficiency=.5))
        split, _ = rule(self.s, model, None)
        self.assertAlmostEqual(float(split[0, 0]), .2*.5*.1*np.sqrt(GAMMA)/.5)

    def test_relative_speed_and_cross_section(self):
        rule = Sectional(stick_probability=.25, turbulent_speed=.5)
        split, k = jax.jit(lambda s: rule(s, self.model, None))(self.s)
        np.testing.assert_array_equal(split, 0.)
        np.testing.assert_array_equal(k, k.swapaxes(0, 1))
        area = np.pi*(3 + np.array([1., .5**(1/3), 0., 1.]))**2
        area[2] = 0.
        np.testing.assert_allclose(k[0, 1], .25*area*np.hypot(self.speed, .5))
        np.testing.assert_allclose(k[1, 1], .25*np.pi*6**2*.5)
        self.assertEqual(k[0, 0, 2], 0.)
        # A common boost, count or shell size cannot change the pair kernel.
        s = self.s._replace(vc=self.s.vc+12., N=self.s.N*.3, volume=jnp.ones(4))
        np.testing.assert_allclose(rule(s, self.model, None)[1], k)

    def test_mach_two_shocks(self):
        rule = Sectional(stick_probability=1., radiative_sticking=True)
        # Rankine-Hugoniot gives density ratio 16/7 and pressure ratio 19/4.
        # Choose Lambda ~ T so the hotter, slower-cooling side takes exactly
        # the transit time of the shock through the smaller cloud's diameter.
        T = 4. * (19/4)/(16/7)
        rho = 16. * (16/7)
        duration = 1./np.sqrt(GAMMA)
        amplitude = (T-4.)/((GAMMA-1)*rho*T*duration)
        cool = Cooling.power_law(amplitude, 1., 1.)
        _, k = jax.jit(lambda s: rule(s, self.model, cool))(self.s)
        geometric = replace(rule, radiative_sticking=False)(self.s, self.model, None)[1]
        np.testing.assert_array_equal(k, k.swapaxes(0, 1))
        np.testing.assert_array_equal(k[0, 0], 0.)
        np.testing.assert_allclose(k[0, 1], geometric[0, 1]*np.array(
            [.5, 1./(1.+2.**(1/3)), 0., .5]))
        # At half the face density the post-shock cooling time doubles.
        supported = self.s._replace(cold_pressure=.5*self.s.confining)
        np.testing.assert_allclose(rule(supported, self.model, cool)[1][0, 1, 0],
                                   geometric[0, 1, 0]/3.)
        for table in (None, Cooling.power_law(amplitude, 1., 1.1)):
            np.testing.assert_array_equal(rule(self.s, self.model, table)[1], 0.)

    def test_registration_and_parameters(self):
        model = replace(self.model, population="sectional")
        self.assertEqual(model.population, Sectional())
        for value in model.population(self.s, model, None):
            np.testing.assert_array_equal(value, 0.)
        model = replace(model, population=Sectional(.2, .8, .5, True))
        saved = {"cloud_"+k: v for k, v in model.metadata(checkpoint=True).items()}
        self.assertEqual(Clouds.from_run(saved), model)
        for name in ("fragment_efficiency", "stick_probability", "turbulent_speed"):
            for bad in (-1., np.inf, np.nan):
                with self.assertRaisesRegex(ValueError, name):
                    Sectional(**{name: bad})
        with self.assertRaisesRegex(ValueError, "stick_probability"):
            Sectional(stick_probability=1.1)
        with self.assertRaisesRegex(ValueError, "radiative_sticking"):
            Sectional(radiative_sticking="False")
