"""The kinetic energy available for stirring is measured in the pair's frame."""

from dataclasses import replace
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose

from rincewind import cloud_sources
from rincewind.cloud_laws import CloudTail, StirredTail
from rincewind.clouds import Clouds, local, rates
from rincewind.feedback import Wake


class InwardFlux(unittest.TestCase):
    gas = Clouds(0., 0., 1., 1., f_turb=.25, f_cool=1., f_mix=1., law="stirred-tail")

    def test_relative_energy_and_galilean_shift(self):
        q = np.array([[1., 4., 100.], [1., -8., 100.], [1., 0., 100.]])
        mass = 20.*4.*np.pi/3.  # radius one with cold P/rho of 1 + 4
        C = np.tile([mass, 0., 0., 0., 1.], (3, 1))
        C[1, 1] = -12.*mass
        KL = np.tile([18., 8.*18.], (3, 1))  # rms 6 on scale 8
        fields = cloud_sources._fields(None, np.ones(3), KL, Wake(entrainment=.25))

        @jax.jit
        def measure(q, C):
            return local(q, C, self.gas, None, fields=fields, cloud_K=6.*C[:, :1],
                         retained_mass=C[:, 0])

        s = measure(q, C)
        x = 1./(1.+np.sqrt(20.))
        # On the cloud scale the hot variance is 9 and the cold variance is 12.
        expected = .25*np.sqrt(x*(1.-x)*(3.**2 + 3.*2.**2 + np.array([16., 16., 0.])))
        assert_allclose(s.radius, 1.)
        assert_allclose(s.inv_mix, expected, rtol=1.e-13)
        assert_allclose(measure(q, 0.*C).inv_mix, 0.)

    def test_early_spreading_and_disappearing_head(self):
        q = np.tile([1., -2., 100.], (5, 1))
        C = np.tile([100.*4.*np.pi/3., 0., 0., 0., 1.], (5, 1))
        z = np.array([1., 1.-1.e-8, .5, 1.e-100, 0.])
        s = local(q, C, self.gas, None, retained_mass=z*C[:, 0])
        law = self.gas.law
        assert_allclose(s.inv_mix, .5*np.sqrt(10.)/11.)
        extension = law.stretch_rate(s, 0., 0.)
        assert_allclose(extension, [0., 1.5*np.sqrt(1.e-8/11.),
                                     1.5*np.sqrt(2.**(1./11.)-1.), 1., 0.], rtol=1.e-7)
        assert_allclose(replace(law, dispersion=False).stretch_rate(s, 0., 0.),
                        CloudTail().stretch_rate(s, 0., 0.))

    def test_registered_coefficient_and_angle_restart(self):
        law = StirredTail(postshock=True, annuli=4, shock_pressure=True)
        model = replace(self.gas, law=law)
        metadata = {"cloud_"+k: v for k, v in model.metadata(checkpoint=True).items()}
        self.assertEqual(Clouds.from_run(metadata), model)
        with self.assertRaisesRegex(ValueError, "dispersion"):
            replace(law, dispersion="false")

    def test_effective_speed_acts_once_on_capture_and_loss(self):
        q = np.array([[1., 32., 100.]])
        C = np.array([[100.*4.*np.pi/3., 0., 0., 0., 1.]])
        geometry = dict(retained_mass=C[:, 0]*.7,
                        fields=lambda s: dict(inv_cool=2., inv_capture=1.))
        a = rates(q, C, self.gas, None, **geometry)
        b = rates(q, C, replace(self.gas, law=CloudTail(), f_turb=.25*np.sqrt(10.)/11.),
                  None, **geometry)
        self.assertTrue(a.grow[0] > 0. and a.loss[0] > 0.)
        assert_allclose(a, b)
