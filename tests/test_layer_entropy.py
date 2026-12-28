"""Energy partition, exact thermal inversion and density-dependent cooling."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp

from rincewind import layer_entropy


def cooling(h, rho):
    # A two-level line with a density at half quenching.
    return rho**2*h/(1.+rho/.1)


class LayerEntropy(unittest.TestCase):
    def test_ideal_isobar(self):
        # Supply two temperatures within a much larger gas table.
        h = np.array([1., 2., 3., 8., 40.])
        cold, hot, sc, sh = 1.5, 7., 1., 2.
        p = layer_entropy.table(h, .4*h, cooling, cold=cold, hot=hot,
                                pressure=.7, cold_variance=sc, hot_variance=sh,
                                logT=np.log10(h))
        t0, tw = .4*cold+sc, .4*hot+sh
        d = (t0/tw)**(2./3.)
        share = (sh-sc*d)/(tw-t0*d)
        self.assertAlmostEqual(p.share, share)
        self.assertAlmostEqual(p.imported, 2.5*(sh-sc))
        self.assertAlmostEqual(p.hot, hot-cold+p.imported)
        b = np.linspace(0., 2.*p.hot, 85).reshape(5, 17)
        total = t0+.4*b
        variance = share*total + (sc-share*t0)*(t0/total)**(2./3.)
        q = p.state(b)
        assert_allclose(q.variance, variance, rtol=1.e-13)
        assert_allclose(q.density, .7/total, rtol=1.e-13)
        assert_allclose(q.gas_enthalpy, 2.5*(total-variance))
        assert_allclose(q.loss, cooling(q.gas_enthalpy, q.density))
        assert_allclose(q.temperature, 10.**np.interp(q.gas_enthalpy, h, np.log10(h)))
        # Interpolating already quenched powers would give a different loss.
        self.assertGreater(np.max(abs(np.interp(b, p.enthalpy, p.loss)/q.loss-1.)), .03)
        A = p.hot+2.
        assert_allclose(p.properties(A)(0., b/A),
                        [q.temperature, q.density, q.variance, q.loss])

    def test_binding_and_pressure_work(self):
        # Integrate the random first law independently through two changes
        # of thermal slope. The last interval continues above the wind.
        h = np.array([1., 2., 4., 10., 20.])
        theta = np.array([.3, .7, .78, 2.3, 6.3])
        share, s = .37, .8
        states = []
        for a, b, x in zip(h[:-1], h[1:], np.diff(theta)/np.diff(h)):
            def derivative(u, v):
                fraction = v/(np.interp(u, h, theta)+v)
                return (share-fraction*x)/(1.5+fraction-2.5*share)

            sol = solve_ivp(derivative, (a, b), [s], t_eval=np.linspace(a, b, 23),
                            method="DOP853", max_step=(b-a)/25., rtol=1.e-12, atol=1.e-13)
            states.extend(zip(sol.t, sol.y[0]))
            s = sol.y[0, -1]
        gas, S = np.array(states).T
        edge = S[gas == 10.][0]
        for refine in [0, 3]:
            p = layer_entropy.table(h, theta, cooling, cold=1., hot=10.,
                                    pressure=10., cold_variance=.8, hot_variance=edge,
                                    refine=refine)
            self.assertAlmostEqual(p.share, share, places=11)
            excess = gas-1.+2.5*(S-.8)
            q = p.state(np.minimum(excess, p.enthalpy[-1]))
            assert_allclose(q.gas_enthalpy, gas, rtol=2.e-11)
            assert_allclose(q.variance, S, rtol=2.e-11)
            total = p.pressure/q.density
            assert_allclose(total, np.interp(gas, h, theta)+S, rtol=2.e-11)
            self.assertGreaterEqual(np.min(S/total), share)
            lower = 1.5*(edge-.8)/(p.hot-(theta[-2]+edge-theta[0]-.8))
            self.assertLessEqual(lower, p.share)

    def test_shear_solution(self):
        h = np.array([1., 10., 40.])
        p = layer_entropy.table(h, .4*h, lambda h, r: 1., cold=1., hot=5.,
                                pressure=2., cold_variance=.5, hot_variance=.8,
                                logT=h/10.)
        # Constant volumetric losses fix the whole profile. Strong
        # deceleration raises the enthalpy above that of the wind.
        slip = np.sqrt(18.*p.hot)
        beta = .3
        path, = p.layers(slip, to_cloud=beta, refine=2)
        A = p.hot+.5*slip**2
        self.assertAlmostEqual(path.available, A)
        self.assertAlmostEqual(path.light.sum(), 1.-beta)
        y = path.fraction
        b = A*(beta*y+(.1-beta)*y*y)
        assert_allclose(path.enthalpy, b, atol=1.e-12)
        self.assertGreater(path.maximum, p.hot)
        q = p.state(b)
        assert_allclose(path.temperature, q.temperature)
        assert_allclose(path.mass, path.volume*q.density)

    def test_adiabatic_limit(self):
        h = np.geomspace(1., 100., 20)
        sc, sh = 1., .25
        hot = (1.4*8.-sh)/.4
        p = layer_entropy.table(h, .4*h, cooling, cold=1., hot=hot,
                                pressure=2., cold_variance=sc, hot_variance=sh)
        self.assertEqual(p.share, 0.)
        q = p.state(np.linspace(0., p.hot, 20))
        assert_allclose(q.variance/sc, (q.density/q.density[0])**(2./3.))
        self.assertIsNone(q.temperature)
        with self.assertRaises(ValueError):
            p.state(p.enthalpy[-1]+1.)

    def test_wind_pressure_fraction_rises(self):
        # Here the cloud starts below the selected share. The blended
        # binding at the inlet differs from that in an ideal donor.
        h = np.array([1., 2., 8., 20.])
        theta = np.array([.4, .6, 2.2, 7.])
        sc, sh = .01, 1.
        p = layer_entropy.table(h, theta, cooling, cold=1., hot=8., pressure=4.,
                                cold_variance=sc, hot_variance=sh)
        self.assertGreater(p.share, sc/(theta[0]+sc))
        self.assertEqual(p.hot, 7.+2.5*(sh-sc))
        self.assertAlmostEqual(p.state(p.hot).density, 4./(theta[2]+sh))
        gas = p.state(np.linspace(0., p.enthalpy[-1], 90))
        fraction = gas.variance*gas.density/p.pressure
        self.assertLessEqual(fraction[0], fraction.min())

    def test_donors_near_thermal_knots(self):
        theta = np.geomspace(.6, 300., 81)
        h = 2.5*theta + 14./(1.+(2./theta)**12)
        for i, j in [(24, 62), (10, 17)]:
            args = dict(pressure=1., cold_variance=.001, hot_variance=.001)
            ref = layer_entropy.table(h, theta, cooling, cold=h[i], hot=h[j], **args)
            for left, right in [(0, -1), (-4, 4), (4, -4)]:
                cold, hot = h[[i, j]] + np.spacing(h[[i, j]])*[left, right]
                with self.subTest(cold=cold, hot=hot):
                    p = layer_entropy.table(h, theta, cooling, cold=cold, hot=hot, **args)
                    self.assertEqual(p.gas_enthalpy[0], cold)
                    self.assertEqual(p.gas_enthalpy[j-i], hot)
                    self.assertTrue(np.all(np.diff(p.enthalpy) > 0.))
                    assert_allclose(p.density, ref.density, rtol=1.e-12)
                    # Include the segment immediately above each omitted knot.
                    b = p.enthalpy[:-1]+.25*np.diff(p.enthalpy)
                    state = p.state(b)
                    expected = np.interp(state.gas_enthalpy, h, theta)
                    assert_allclose(1./state.density-state.variance, expected, rtol=1.e-12)

    def test_invalid_donors(self):
        args = dict(enthalpy=[1., 2., 5.], theta=[.4, .8, 2.], cooling=cooling,
                    cold=1., hot=2., pressure=1., cold_variance=.1, hot_variance=.2)
        for change in [dict(hot=6.), dict(hot_variance=.01), dict(theta=[.4, 1., 2.]),
                       dict(hot_variance=1.e9), dict(cold_variance=-1.),
                       dict(cooling=lambda h, rho: -1.)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                layer_entropy.table(**(args | change))


if __name__ == "__main__":
    unittest.main()
