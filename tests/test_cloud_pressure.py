"""Separate hot thermal energy from the pressure confining each cloud."""

from dataclasses import replace
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from rincewind.cloud_laws import MixingParcel, TurbulentInterface
from rincewind.clouds import Clouds, Exchange, Sizes, local, rates
from rincewind.multiphase import CP, exchange_cells, frequency_cells
from rincewind.physics import GAMMA, Cooling
from rincewind.population import Sectional


class CloudPressure(unittest.TestCase):
    m = 16*np.pi/3  # Unit radius for P = 4 and T_c = 1.
    model = Clouds(0., 0., m, 1.)
    q = np.array([[1., 2., 4.]])
    c = np.array([[m, 0., m*CP, 0., 1.]])
    cool = Cooling.power_law(.03, 2., 1.)

    def test_density_and_temperature_contrasts(self):
        q = np.vstack((self.q, [1., 2., 1.], [1., 2., 4.]))
        c = np.vstack((self.c, self.c, 0.*self.c))
        base = rates(q, c, self.model, self.cool)
        np.testing.assert_array_equal(base, rates(q, c, self.model, self.cool, confining=q[:, 2]))
        r = rates(q, c, self.model, self.cool, confining=np.full(3, 32.))
        np.testing.assert_allclose(r.chi, [32., 32., 0.])
        np.testing.assert_allclose(r.radius, [.5, .5, 0.])
        np.testing.assert_allclose(r.tcc, np.sqrt(2)*base.tcc)
        np.testing.assert_allclose(r.drag, base.drag/4)
        np.testing.assert_array_equal(r.tcool, base.tcool)
        np.testing.assert_array_equal(np.asarray(r[:3])[:, 1:], 0.)
        with self.assertRaisesRegex(ValueError, "per shell"):
            local(q, c, self.model, self.cool, confining=np.ones((1, 3)))

    def test_mach_and_parcel_enthalpy(self):
        for law in ("ng24-loss", TurbulentInterface(mach=.6)):
            model = replace(self.model, law=law)
            base = rates(self.q, self.c, model, self.cool)
            r = rates(self.q, self.c, model, self.cool, confining=np.array([32.]))
            # Both laws have the same thermal Mach number before and after compression.
            np.testing.assert_allclose(r.loss*r.tcc, base.loss*base.tcc)
        model = replace(self.model, law=MixingParcel())
        r = rates(self.q, self.c, model, self.cool, confining=np.array([32.]))
        # Mixing two parts at T=1 with one at T=4 gives T=2. Here the
        # eddy rate is 0.4 and both cooling and escape rates are 0.08.
        np.testing.assert_allclose(r.grow, .5*model.f_cool*4*np.pi*.5**2*.2)
        np.testing.assert_allclose(r.loss, 2*r.grow)

    def test_dense_cooling(self):
        q = np.array([[1., 0., 4.]])
        model = replace(self.model, law="dutta25")
        base = rates(q, self.c, model, self.cool)
        r = rates(q, self.c, model, self.cool, confining=np.array([32.]))
        # The faster cold-side cooling exactly cancels the geometric change.
        self.assertGreater(float(r.grow[0]), 0.)
        np.testing.assert_allclose(r.grow, base.grow)
        model = replace(self.model, mass=Sizes((self.m, 2*self.m), (.5, .5)))
        c = np.stack((self.c, self.c))
        rule = Sectional(stick_probability=1., turbulent_speed=2., radiative_sticking=True)

        def odds(p):
            s = local(q, c, model, self.cool, confining=np.array([p]))
            k = rule(s, model, self.cool)[1]
            geometric = 2*np.pi*(s.radius[:, None]+s.radius)**2
            return k/(geometric-k)

        # Shock transit time halves while post-shock density increases eightfold.
        np.testing.assert_allclose(odds(32.), 4*odds(4.))

    def test_midpoint_and_donor_with_eddy_energy(self):
        # Hot mass 1, volume 2, T_hot = 4, thermal pressure 2, eddy pressure 3.
        U = jnp.array([[1., 0., 6.+9., 0.]])
        KL = jnp.array([[9., 4.5]])
        C = jnp.array([[.2, 0., .2*CP, 0., 1.]])
        V, phi, dt = jnp.array([2.]), jnp.zeros(1), .02

        def growth(s, model, cooling):
            return Exchange(grow=.1*s.confining)

        model = Clouds(0., 0., .2, 1., law=growth)
        for confine, pturb in ((False, 0.), (True, 3.)):
            options = dict(KL=KL, confinement=confine)
            freq = frequency_cells(U, C, V, phi, model, **options)
            np.testing.assert_allclose(freq, .1*(2.+pturb)*(1.+1./.2))
            advance = jax.jit(lambda U, C: exchange_cells(U, C, V, phi, dt, model, **options))
            gas, cold, ledger, peak = advance(U, C)
            self.assertLess(float(peak), model.step_fraction)
            half = .5*dt*.1*(2.+pturb)
            pmid = 2.*(1.-GAMMA*half) + pturb*(1.-half)
            G = dt*.1*pmid
            np.testing.assert_allclose(ledger.grow, G, rtol=1.e-13)
            np.testing.assert_allclose(ledger.radius, (3*(.2+half)/(4*np.pi*pmid))**(1/3))
            np.testing.assert_allclose(ledger.KL, (1.-G)*KL)
            np.testing.assert_allclose(gas[:, 2]-ledger.KL[:, 0], 6.*(1.-G)**GAMMA)
            np.testing.assert_allclose(gas[:, 2]+cold[:, 2]+ledger.radiation, U[:, 2]+C[:, 2])
