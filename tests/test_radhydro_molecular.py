"""Conservation and controlled limits of a cold molecular sphere."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.radiation.atoms import EV, K_B
from rincewind.radhydro import h2, lyman_werner as lw, molecular as m, rotation


def budget(q, ion=0.):
    assert_allclose(q["atomic"]+q["molecular"]+ion, 1.)
    assert_allclose(q["molecular"]-q["molecular"][0], 2*(q["formed"]-q["broken"]), atol=1.e-12)
    assert_allclose(q["pumped"]+q["continuum"]+q["escaped"], q["incident"])
    total = q["thermal"] + q["binding"] + q["emitted"] - q["absorbed"] - q["other_heat"]
    assert_allclose((total-total[0])/q["thermal"][0], 0., atol=1.e-10)


class MolecularTests(unittest.TestCase):
    def test_grain_growth_at_fixed_temperature(self):
        # Perturb the projected area. A thermostat holds the gas at 75 K.
        n, T, a0, ion = 1.e5, 75., 1.e-21, .02
        t0 = 1./(2*n*h2.formation(T, 12., a0))

        def source(t, gas):
            area = a0*(1+t/t0)**2
            uv = m.light(gas, 0., area)
            formed = h2.formation(T, 12., area)*n*gas.atomic
            rot = rotation.thermal(T)
            power = formed*(rot.energy - 1.5*K_B*T - .2*EV)
            power += .5*gas.molecular*rot.cooling
            return m.Sources(area, 12., uv, power)

        ages = np.linspace(0., 1., 11)
        q = m.follow(T, n, 1.e24, t0*ages, source, ion=ion, tol=1.e-9)
        assert_allclose(q["temperature"], T)
        assert_allclose(q["atomic"], (1-ion)*np.exp((1-(1+ages)**3)/3))
        budget(q, ion)

    def test_broadcast_photon_groups(self):
        q = m.Gas(50., 1.e5, 1.e23, .9, .1)
        uv = m.light(q, 1.e8, 2.e-21, b=[1., 2.])
        assert_allclose(uv.pumped+uv.continuum+uv.escaped, uv.incident)
        self.assertEqual(uv.incident.shape, (2,))
        assert_allclose(np.sum(uv.incident), 3.e8/q.column)

    def test_breakup_in_thin_gas(self):
        def source(t, gas):
            return m.Sources(0., 0., m.light(gas, lw.DRAINE_FLUX, 0.))

        t = np.linspace(0., 10., 11)
        q = m.follow(50., 2.e5, 1.e9, t/lw.DRAINE_RATE, source, f0=.05, tol=1.e-9)
        assert_allclose(q["molecular"], .05*np.exp(-t))
        assert_allclose(q["thermal"]+q["cooling"], q["thermal"][0] + .4*EV*q["broken"])
        budget(q)

    def test_isobaric_sphere_with_embedded_emission(self):
        def source(t, gas):
            uv = m.light(gas, [1.e10, 1.e11], 1.5e-21, photon=np.array([12., 13.])*EV,
                         born=1.e-14)
            return m.Sources(1.e-21, 24., uv)

        times = [0., 1.e9, 1.e10]
        q = m.follow(100., 1.e5, 1.e24, times, source, isobaric=True, ortho=.75)
        self.assertGreater(q["temperature"][-1], 120.)
        f = q["molecular"]
        assert_allclose(q["nH"]*q["temperature"]*(1.1-.5*f), 1.1e7)
        assert_allclose(q["column"]/1.e24, (q["nH"]/1.e5)**(2./3.))
        self.assertGreater(q["broken"][-1], 0.)
        self.assertGreater(q["continuum"][-1], 0.)
        self.assertGreater(q["cooling"][-1], 0.)
        budget(q)

    def test_gross_reaction_heat_at_equilibrium(self):
        # Set illumination to dissociate exactly as many molecules as form.
        def source(t, gas):
            R = h2.formation(gas.temperature, 14., 1.e-21)
            unit = m.light(gas, 1., 2.e-21)
            flux = R*gas.nH*gas.atomic/(lw.YIELD*unit.pumped)
            return m.Sources(1.e-21, 14., m.light(gas, flux, 2.e-21))

        q = m.follow(50., 1.e5, 1.e21, [0., 1.e9], source, f0=.5)
        assert_allclose(q["molecular"], .5)
        assert_allclose(q["thermal"] + q["cooling"], q["thermal"][0] + .6*EV*q["formed"])
        self.assertGreater(q["temperature"][-1], 50.)
        budget(q)

    def test_dense_cloud_response(self):
        # Linearized nonmolecular power in the example in docs/molecular.md.
        T0, n0, N0 = 103.5, 1.0943e5, 1.266e24

        def source(t, gas):
            uv = m.light(gas, 1.47e11, 1.45e-21, born=5.4e-14)
            power = 4.e-26*(T0-gas.temperature) + 1.08e-24*(1.-gas.nH/n0)
            return m.Sources(1.02e-21, 23.84, uv, power)

        for fixed, expected in [(False, 120.1), (True, 114.8)]:
            q = m.follow(T0, n0, N0, [0., 3.15576e9], source, ion=.00037,
                         other=.084, isobaric=fixed)
            self.assertAlmostEqual(q["temperature"][-1], expected, delta=.1)
            T, pairs = q["temperature"], q["molecular"]/2
            energy = K_B*T*(1.08437-pairs)*(2.5 if fixed else 1.5)
            energy += pairs*rotation.thermal(T).energy
            assert_allclose(q["thermal"], energy, rtol=1.e-12)
            budget(q, .00037)

    def test_reject_unsupported_cloud(self):
        def source(t, gas):
            return m.Sources(0., 0., m.light(gas, 0., 0.), 1.e-12)

        with self.assertRaisesRegex(ArithmeticError, "300 K"):
            m.follow(50., 1.e5, 1.e24, 1., source)
        with self.assertRaisesRegex(ValueError, "initial"):
            m.follow(50., 1.e5, 1.e24, 1., source, f0=.5, ion=.8)
        with self.assertRaisesRegex(ValueError, "LW"):
            m.light(m.Gas(50., 1.e5, 1.e24, .5, .5), 1.e8, 0., photon=14.*EV)
