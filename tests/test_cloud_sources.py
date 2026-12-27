"""Independent checks of the per-cell cloud energy and composition ledgers."""

from dataclasses import replace
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from rincewind.clouds import Clouds, Exchange, Sizes
from rincewind.cold_flow import velocity
from rincewind.multiphase import CP, cloud_temperature, exchange_cells, frequency_cells
from rincewind.physics import GAMMA
from rincewind.population import Sectional
from rincewind.wind import simulate


def cross_pairs(s, model, cooling):
    """Allow only collisions between the first two bins."""
    K = jnp.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 0.]])
    return 0., K[..., None]*s.volume


cross_pairs.sectional = True


class Pair(unittest.TestCase):
    model = Clouds(0., 0., Sizes([1., 2., 3.], [1/3, 2/3, 0.]), .125,
                   population=cross_pairs, f_mix=0., f_cool=0., c_drag=0.)
    volume = jnp.array([100.])
    phi = jnp.array([-1.])
    gas = jnp.array([[10., 0., 50., 10., 1., 9.]])
    T = jnp.array([[.125], [.25], [.125]])
    # Final two columns label the material initially in each cold parent.
    cold = jnp.array([[[1., -2., 1.*(CP*.125+2.-1.), 1., 1., 1., 0.]],
                      [[2., 8., 2.*(CP*.25+8.-1.), 0., 1., 0., 2.]],
                      [[0.]*7]])

    def test_inelastic_merger_velocity_enthalpy_and_composition(self):
        args = self.gas, self.cold, self.volume, self.phi
        freq = frequency_cells(*args, self.model, temperature=self.T)
        gas, cold, b, peak = exchange_cells(*args, .08, self.model, temperature=self.T)
        np.testing.assert_allclose([freq, peak], [1., .08])
        np.testing.assert_array_equal(gas, self.gas)
        np.testing.assert_allclose(velocity(cold)[:, 0], [-2., 4., 2.])
        np.testing.assert_allclose(cloud_temperature(cold, self.phi, self.model)[:, 0],
                                   [.125, .25, (.125+2*.25)/3])
        # The distinct parents have reduced mass 2/3 and relative speed 6.
        np.testing.assert_allclose(b.collision_loss, 12.*b.coagulate)
        np.testing.assert_allclose(b.projection_loss, 0., atol=1.e-14)
        np.testing.assert_allclose(cold[2, 0, 3:], b.coagulate[0]*jnp.array([1., 1., 1., 2.]))

    def test_strip_across_bin_boundary(self):
        def loss(s, model, table):
            return Exchange(loss=1. if model.mass == 2. else 0.)

        model = replace(self.model, population=Sectional(), law=loss)
        # The second stream starts just above sqrt(2) in individual mass.
        cold = self.cold.at[1, 0, 4].set(2./1.42)
        gas, after, b, peak = exchange_cells(self.gas, cold, self.volume, self.phi, .06,
                                             model, temperature=self.T)
        self.assertLess(peak, model.step_fraction)
        np.testing.assert_array_equal(after[1:], 0.)
        np.testing.assert_allclose(b.collision_loss, 0.)
        np.testing.assert_allclose(b.projection_loss, .5*(1.94/2.94)*6.**2)
        np.testing.assert_allclose(after[0, 0, 5:], [1., 1.94])
        np.testing.assert_allclose(gas[0, 4:], [1., 9.06])
        np.testing.assert_allclose((gas-self.gas)[0, 2]+(after-cold)[:, 0, 2].sum(),
                                   -b.projection_loss[0])

    def test_invalid_kernel(self):
        def asymmetric(s, m, table):
            return 0., jnp.triu(jnp.ones((3, 3)))[..., None]
        asymmetric.sectional = True
        model = replace(self.model, population=asymmetric)
        rate = frequency_cells(self.gas, self.cold, self.volume, self.phi, model)
        self.assertTrue(np.isnan(rate))
        with self.assertRaisesRegex(ValueError, 'increasing'):
            replace(model, mass=Sizes([1., 1.], [.5, .5]))


class ExchangeCells(unittest.TestCase):
    def test_two_thermal_switches_in_one_step(self):
        # Three shells with a substantial or negligible warm population.
        # In pure growth Th falls as Mh^(gamma-1). The warm bin stops first.
        size = Sizes([.1, 1.], [.5, .5])
        T = jnp.array([[.1, .1, .997], [.999, .999, .999]])
        M = jnp.array([[.25, .25, .25], [.25, 1.e-90, .25]])
        rates = M/.25
        model = Clouds(0., 0., size, .1, law=lambda s, m, tab: Exchange(grow=s.N*m.mass/.25))
        V = jnp.ones(3)
        gas = V[:, None]*jnp.array([1., 0., 1./(GAMMA-1), 1.])
        cold = jnp.stack((M, 0.*M, CP*T*M, 0.*M, M/jnp.array(size.masses)[:, None]), -1)
        gas, _, b, peak = exchange_cells(gas, cold, V, 0.*V, .01, model, temperature=T)
        warm = (1.-T[1]**1.5)*rates[1]/rates.sum(0)
        cool = jnp.minimum(.01, 1.-T[0]**1.5-warm)
        np.testing.assert_allclose(b.grow, jnp.stack((cool, warm)), rtol=2.e-12)
        np.testing.assert_allclose((GAMMA-1)*gas[:, 2], gas[:, 0]**GAMMA)
        self.assertTrue((b.radiation >= 0.).all())
        self.assertLess(float(peak), model.step_fraction)

    def test_wind_and_model_roundtrip(self):
        grid = Sizes([1.e-8, 2.e-8, 4.e-8], [0., 1., 0.])
        model = Clouds(.002, .3, grid, .0025, law="mixing-parcel",
                       population=Sectional(.3, .4, turbulent_speed=.05))
        run = simulate(n=32, end=.006, frames=2, clouds=model)
        self.assertEqual(Clouds.from_run(run), model)
        self.assertTrue(np.all(run["cold_classes"][-1, ..., 0].sum(1) > 0.))
        for key in ("cloud_fragmented", "cloud_coagulated", "cloud_collision_loss",
                    "cloud_projection_loss", "cloud_grown", "cloud_shed"):
            self.assertGreater(run[key][-1], 0.)
        for key in ("residual", "cold_residual", "hot_residual"):
            np.testing.assert_allclose(run[key], 0., atol=2.e-10)
