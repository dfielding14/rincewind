"""Check the level balance, the energy budget and the escaping [C II] line."""
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad

from rincewind.radhydro import Wind, charge, cii, fine, plasma
from rincewind.radiation.atoms import K_B
from rincewind.radiation.clouds import sphere_weights


def example():
    """H, He and C with illustrative, temperature-independent downward rates."""
    T = np.array([50., 300., 2000., 1.e4])
    k = np.zeros((len(T), 1, 3, 3))
    k[:, 0, 0] = [2.e-7, 8.e-10, 0.]
    ref = 2*cii.ENERGY*np.exp(-cii.ENERGY/(K_B*T[:, None, None]))*k[:, :, 0]
    data = dict(T=T[:3], index=[6], k=k[:3], reference=ref[:3],
                A=[[cii.A, 1., 0.]], dE=[[cii.ENERGY, 0., 0.]], g=[[2., 0., 0.]])
    zero = np.zeros((len(T), 12))
    rates = dict(Z=[1, 2, 6], abundance=[1., .1, 2.e-4], atomic_weight=[1., 4., 12.],
                 logT=np.log10(T), energy=[20.], threshold=[13.6, 0., 24.6, 54.4, 0.,
                 11.3, 24.4, 47.9, 64.5, 392., 490., 0.], impact=zero, recombination=zero,
                 sigma=np.zeros((12, 1)), cool_H0=zero.copy())
    emitted = np.zeros((len(T), 12, 2))
    emitted[:, 6, -1] = ref[:, 0, 0]
    rates["cool_H0"][:, 6] = ref[:, 0, 1]
    return rates, emitted, data


class GroundTerms(unittest.TestCase):
    def test_reject_double_counting(self):
        rates, emitted, data = example()
        with self.assertRaisesRegex(ValueError, "H I"):
            plasma(dict(rates, cool_H0=rates["impact"]), emitted, fine_structure=data)
        emitted[:, :, 0] = emitted[:, :, -1]
        with self.assertRaisesRegex(ValueError, "transported"):
            plasma(rates, emitted, fine_structure=data)

    def test_nei_loses_only_finite_power(self):
        rates, emitted, data = example()
        net = plasma(rates, emitted, fine_structure=data)
        x = np.zeros(12)
        x[[0, 2, 6]] = 1.
        wind = Wind([0., 1.e18, 2.e18], 1.e18, net, self_light=False)
        n, T, dt = 1.e5, 155., 1.e5
        start = wind.initial(n, T, ions=x)
        end = wind.advance(start, dt)
        carbon = 2.e-4*n
        down = n*8.e-10 + carbon*2.e-7
        expected = carbon*cii.emission(T, down).power*wind.grid(end).volume.sum()*dt
        assert_allclose(end.energy[0], expected, rtol=2.e-5)
        assert_allclose(end.photons, 0.)
        self.assertLess(abs(wind.residuals(end)["energy"])/expected, 1.e-9)
        at = charge.interval(net.logT, np.array([1.e4]))
        assert_allclose(fine.correction(net, at, x[None, :]*n, np.array([carbon])), 0.)

    def test_level_balance(self):
        rng = np.random.default_rng(3)
        for rates in rng.uniform(size=(8, 6)):
            a, b, c, d, e, f = rates
            Q = np.array([[-a-b, d, e], [a, -d-c, f], [b, c, -e-f]])
            p = fine.populations(rates[:3], rates[3:])
            assert_allclose(Q @ p, 0., atol=1.e-15)
            assert_allclose(p.sum(), 1.)
            self.assertTrue(np.all(p >= 0.))

    def test_molecular_colliders(self):
        rates, emitted, data = example()
        net = plasma(rates, emitted, fine_structure=data)
        paired = net._replace(fine_structure=fine.molecular(net))
        T = np.array([50., 50.])
        ne = np.ones_like(T)
        at = charge.interval(net.logT, T)
        number = np.zeros((2, len(net.weight)+1))
        number[:, 6] = 1.  # C⁺/cm³
        number[:, 0] = [1000., 0.]
        number[:, -1] = [0., 500.]  # H₂/cm³, same H nuclei in both zones
        loss = fine.correction(paired, at, number, ne)
        atomic = fine.correction(net, at, number[:, :-1], ne)
        down = 2.e-7 + cii.collisions(T[1], 0., 0., 500.)
        expected = cii.emission(T[1], down).power - cii.emission(T[1], 2.e-7).power
        assert_allclose(loss-atomic, [0., expected], atol=1.e-32)
        # Check spin averages at two LAMDA temperatures omitted from the fit.
        assert_allclose(fine._oxygen_h2([60., 320.])*1.e10,
                        [[1.565, 1.069, .03036], [2.462, 1.838, .06055]], rtol=.017)

    def test_thermal_limit_and_trapping(self):
        T = 100.
        ratio = 2.*np.exp(-cii.ENERGY/(K_B*T))
        down = cii.collisions(T, 0., 0., 1.e15)
        assert_allclose(cii.emission(T, down).upper, ratio/(1.+ratio))
        assert_allclose(1./cii.K_KMS, 3.e15, rtol=.03)
        down = np.array([1.e-12, 1.e-6, 1.e-3])
        thin = cii.emission(T, down)
        thick = cii.emission(T, down, column=1.e19, sigma=1.e5)
        self.assertTrue(np.all(thick.upper > thin.upper))
        self.assertTrue(np.all(thick.power < thin.power))
        assert_allclose(thick.power[0], thin.power[0], rtol=1.e-4)
        loss = cii.ENERGY*down*(ratio*(1.-thick.upper)-thick.upper)
        assert_allclose(thick.power, loss, rtol=1.e-10)
        def integrand(x):
            profile = np.exp(-x*x)
            return profile*sphere_weights(thick.tau[1]*profile)[0]
        assert_allclose(thick.escape[1], 2*quad(integrand, 0., 8.)[0]/np.sqrt(np.pi))
