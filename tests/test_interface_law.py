"""Pressure-confined spheres in a hot gas with unit density and sound speed."""

from dataclasses import replace
import unittest

import jax
import numpy as np

from rincewind.cloud_laws import MixingParcel, TurbulentInterface
from rincewind.clouds import Clouds, rates
from rincewind.physics import GAMMA, Cooling


def spheres(slip, chi=100.):
    """One unit-radius cloud per cell."""
    q = np.tile([1., 0., 1./GAMMA, 1.], (len(slip), 1))
    q[:, 1] = slip
    C = np.tile([4*np.pi/3, 0., 0., 0., 1.], (len(slip), 1))
    C[:, 0] *= chi
    return q, C


class InterfaceLaw(unittest.TestCase):
    model = Clouds(0., 0., 1., .01/GAMMA, law="turbulent-interface")

    def test_laminar_limit(self):
        q, C = spheres([0., 1.5, -1.5, 1.e-220])
        for cooling in (None, Cooling.power_law(.1, .5, self.model.temperature)):
            r = rates(q, C, self.model, cooling)
            np.testing.assert_array_equal(r, rates(q, C, replace(self.model, law="fb22"), cooling))

    def test_turbulence_can_reverse_mass_growth(self):
        # Two runs in Ghosh et al. (2026), Table 1, with wind Mach 0.5 and
        # turbulent Mach 0.67. The cold gas survives at alpha=0.1, dies at 0.5.
        q, C = spheres([.5, -.5])
        alpha = np.array([.1, .5])
        fields = lambda s: dict(sigma=.67, inv_cool=1./(20.*alpha))
        r = jax.jit(lambda q, C: rates(q, C, self.model, None, fields=fields))(q, C)
        base = rates(q, C, replace(self.model, law="fb22"), None, fields=fields)
        self.assertTrue(np.all(base.grow > base.loss))
        t_star = 10./np.hypot(.5, .67/.6)
        np.testing.assert_allclose(r.loss*t_star/C[:, 0], .6)
        np.testing.assert_allclose(r.grow/r.loss, (t_star/(20.*alpha))**[.25, .5])
        np.testing.assert_allclose(r.drag, base.drag)
        self.assertGreater(r.grow[0], r.loss[0])
        self.assertLess(r.grow[1], r.loss[1])

    def test_comoving_floor_mask_and_no_double_counting(self):
        q, C = spheres([0.]*4)
        C[2] = 0.
        q[3, 2] = self.model.temperature
        model = replace(self.model, law=TurbulentInterface(mach=.3))
        def fields(s):
            return dict(sigma=np.array([.2, .6, .6, .6]), inv_mix=1.e6,
                        inv_cool=np.array([.05, 0., 1., 1.]))
        r = rates(q, C, model, None, fields=fields)
        np.testing.assert_allclose(r.loss[:2]/C[:2, 0], [.03, .06])
        np.testing.assert_allclose(r.grow[0], r.loss[0])
        np.testing.assert_array_equal(r.grow[1:], 0.)
        np.testing.assert_array_equal(r.loss[2:], 0.)
        np.testing.assert_array_equal(r.drag, 0.)

    def test_temperature_and_cold_cooling_are_local(self):
        chi = np.array([10., 100., 1000.])
        q, C = spheres([0., .1, .2], chi)
        temperature = 1./(GAMMA*chi)
        for law in ("ng24-loss", "dutta25", TurbulentInterface(mach=.3)):
            model = replace(self.model, law=law)
            def evaluate(q, C, T):
                return rates(q, C, model, None, temperature=T,
                             fields=lambda s: dict(inv_cool=1., inv_cold=10.))
            r = jax.jit(evaluate)(q, C, temperature)
            np.testing.assert_allclose(r.chi, chi)
            if law == "dutta25":
                cs = chi[0]**-.5
                floor = .19*cs*(10./(GAMMA*cs))**.25
                np.testing.assert_allclose(r.grow[0]/C[0, 0], 6.*cs*floor)
            elif law == "ng24-loss":
                np.testing.assert_allclose(r.loss/C[:, 0], q[:, 1]/(2*np.sqrt(chi*(1+q[:, 1]))))
            else:
                np.testing.assert_allclose(r.loss/C[:, 0], .6*np.hypot(q[:, 1], .5)/np.sqrt(chi))

    def test_options_and_archive(self):
        for opts in (dict(mach=-1.), dict(mach=np.nan), dict(efficiency=0.), dict(efficiency=np.inf)):
            with self.assertRaises(ValueError):
                TurbulentInterface(**opts)
        for residence in (0., -1., np.inf, np.nan):
            with self.assertRaisesRegex(ValueError, "residence"):
                MixingParcel(residence=residence)
        for law in (TurbulentInterface(.3, .4), MixingParcel(.1, .5, 7.)):
            model = replace(self.model, law=law)
            data = {"cloud_"+k: v for k, v in model.metadata(checkpoint=True).items()}
            self.assertEqual(Clouds.from_run(data), model)

    def test_parcel_supply_and_recycling(self):
        q, C = spheres([1., -1., 1., 1., 0.])
        model = replace(self.model, law="mixing-parcel")
        da = np.array([0., .1, 2., 1.e8, 0.])
        fields = lambda s: dict(inv_cool=da*.1)
        r = rates(q, C, model, None, fields=fields)
        base = rates(q, C, self.model, None, fields=fields)
        np.testing.assert_allclose(r.drag, base.drag)
        # Entrain hot mass through a spherical surface. The enthalpy at
        # Tmix requires ten times as much cold as hot mass in the parcel.
        hot = 2*4*np.pi*.1*abs(q[:, 1])*np.maximum(1., da**.25)
        np.testing.assert_allclose(r.grow + r.loss/10., hot)
        np.testing.assert_allclose(r.grow, 5.*da/(1.+5.*da)*hot)
        np.testing.assert_allclose(r.loss[0], base.loss[0])
        np.testing.assert_allclose(r.loss[2], r.grow[2])
        self.assertGreater(r.loss[3], 0.)  # Small escape fraction, still finite.
        self.assertEqual(r.grow[4], 0.)

    def test_capture_changes_probability_at_fixed_supply(self):
        q, C = spheres([1., 1., 1., 1.])
        model = replace(self.model, law=MixingParcel(cooling_path=True))
        fields = lambda s: dict(inv_capture=np.array([0., .02, .18, 1.]),
                                inv_cool=np.array([1.6, 1.6, 1.6, 0.]))
        r = rates(q, C, model, None, fields=fields)
        supply = 2*4*np.pi*.1*np.array([2., 2., 2., 1.])
        np.testing.assert_allclose(r.grow+r.loss/10., supply)
        np.testing.assert_allclose(r.grow/supply, [0., .5, .9, 0.])
        with self.assertRaisesRegex(ValueError, "inv_capture"):
            rates(q, C, model, None)
        with self.assertRaisesRegex(ValueError, "cooling_path"):
            MixingParcel(cooling_path="yes")

    def test_path_to_cloud_floor_distinguishes_identical_mixed_times(self):
        # Cooling curves of Abruzzo et al. (2022, Fig. 14). Below Tmix
        # the ratio t_cool(T)/t_cool(Tmix) is max(1/eta, (T/Tmix)^2).
        model = replace(self.model, law=MixingParcel(cooling_path=True))
        q, C = spheres([1.])
        Tc, Tm = model.temperature, 10.*model.temperature
        for eta in (1., 2., 6., 60.):
            T = np.unique([Tc, Tm/np.sqrt(eta), Tm])
            ratio = np.maximum(1./eta, (T/Tm)**2)
            table = Cooling(T, T**2/((GAMMA-1.)*q[0, 2]*ratio))
            t = GAMMA*(np.log(10./np.sqrt(eta))/eta+.5*(1.-1./eta))
            r = rates(q, C, model, table)
            np.testing.assert_allclose(r.tcool, 1.)
            np.testing.assert_allclose(r.grow/r.loss, 5./t)
            np.testing.assert_allclose(r.grow+r.loss/10., 2*4*np.pi*.1*10.**.25)
        # The table ends before the cloud temperature. The gas can still
        # enter the layer but cannot condense through the missing interval.
        r = rates(q, C, model, Cooling.power_law(1., 0., 2.*Tc))
        self.assertEqual(float(r.grow[0]), 0.)
        self.assertGreater(float(r.loss[0]), 0.)

    def test_high_contrast_turbulent_box(self):
        # George et al., arXiv:2507.20962 Fig. 1c, Mach ~0.5.
        # Cold mass grows at tcool/tcc,sigma=0.01 and shrinks at 0.1.
        q, C = spheres([0., 0.], chi=1000.)
        model = replace(self.model, temperature=.001/GAMMA, law="mixing-parcel")
        tcc = np.sqrt(1000.)/.5
        fields = lambda s: dict(sigma=.5, inv_cool=1./(tcc*np.array([.01, .1])))
        r = jax.jit(lambda q, C: rates(q, C, model, None, fields=fields))(q, C)
        base = rates(q, C, replace(model, law="turbulent-interface"), None, fields=fields)
        self.assertTrue(np.all(base.grow > base.loss))
        np.testing.assert_allclose(r.grow/r.loss, [3., .3])
        np.testing.assert_array_equal(r.drag, 0.)
