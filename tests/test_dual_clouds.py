"""Cloud exchange and spectra with separate stellar and wake eddies."""

from dataclasses import replace
import unittest

import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from rincewind.cloud_sources import exchange_cells
from rincewind.clouds import Clouds, Exchange, Sizes
from rincewind.emission import shell_luminosity
from rincewind.feedback import Wake
from rincewind.observables import Units


class DualClouds(unittest.TestCase):
    def test_wake_deposition_and_shared_dropout(self):
        model = Clouds(0., 0., 1., 1., law=lambda s, m, table: Exchange(.5, .1, .3))
        wake = Wake(length=1.3)
        gas = jnp.array([[2., 4., 21., 0.]])
        cold = jnp.array([[1., 0., 2.5, 0., 1.]])
        KL = jnp.array([[3., 30., 2., .04]])
        args = gas, cold, jnp.array([2.]), 0., .03, model
        u, c, b, _ = exchange_cells(*args, KL=KL, wake=wake, confinement=True)
        _, _, single, _ = exchange_cells(*args, KL=KL[:, :2]+KL[:, 2:], wake=wake, confinement=True)
        # With fixed rates, splitting the energy cannot change heat, radius or radiation.
        assert_allclose(b.radius, single.radius)
        assert_allclose(b.radiation, single.radiation)
        assert_allclose(u[:, 2]+c[:, 2]+b.radiation, gas[:, 2]+cold[:, 2])
        f = b.grow/(2.+.5*b.loss)
        self.assertGreater(b.wake_energy[0], 0.)
        deposit = b.wake_energy[0]*np.array([1., wake.length*b.radius[0]])
        assert_allclose(b.KL[0, :2], (1.-f)*KL[0, :2])
        assert_allclose(b.KL[0, 2:], (1.-f)*KL[0, 2:]+(1.-.5*f)*deposit)
        assert_allclose(b.dropout, f*(5.+.5*b.wake_energy))

    def test_archived_stirring_at_each_cloud_radius(self):
        V, R = 4*np.pi/3, np.array([.005, .04])
        masses = V*R**3*28.
        model = Clouds(0., 0., Sizes(masses, [.5, .5]), .25)
        units = Units(1., 1., 1.)
        cold = np.array([[[.2, 0., .125, 0., .2/m]] for m in masses])
        run = dict(edges=[[0., 1.]], q=[[[1., 0., 4., 0.]]], cold_classes=[cold],
                   cloud_temperature=.25, cooling=[[.25, 1.], [2., 1.]], wake_entrainment=.5,
                   cloud_confinement=True, pressure_total=[[7.]],
                   turbulent_energy=[[4.5*V]], turbulent_length=[[.54]])
        single = shell_luminosity(run, units=units, model=model)[0, 0]
        run.update(stellar_turbulent_energy=[[3.*V]], stellar_turbulent_length=[[.8]],
                   wake_turbulent_energy=[[1.5*V]], wake_turbulent_length=[[.02]])
        split = shell_luminosity(run, units=units, model=model)[0, 0]
        # Only the larger class samples the full wake variance. Both are below the stellar scale.
        variance = 6.*(R/.8)**(2/3) + 3.*np.minimum(1., R/.02)**(2/3)
        rate = .5*np.sqrt(variance)/R
        grow = 6.*.2/np.sqrt(28.)*np.sqrt(rate*(2/3)/.25)
        specific = 2.5*(4.-.25)+4.5
        assert_allclose(split, grow.sum()*specific*units.luminosity_erg_s)
        self.assertGreater(split, 1.2*single)

        def law(s, m, table):
            return Exchange(grow=s.sigma**2*(s.radius/s.driving_length)**(2/3))

        custom = shell_luminosity(run, units=units, model=replace(model, law=law))
        assert_allclose(custom[0, 0], variance.sum()*specific*units.luminosity_erg_s)
