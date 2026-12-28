"""Compare the common velocity law to exact examples and independent couplings."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import linprog

from rincewind import charge_transport as transport, shear


class ChargeTransport(unittest.TestCase):
    def test_optimal_variance_agrees_with_direct_search(self):
        from scipy.optimize import minimize_scalar

        rng = np.random.default_rng(153)
        for b, r, u in 10.**rng.uniform(-3., 3., size=(50, 3)):
            # Unit pressure and thermal P/rho. Search over normal variance.
            def incoming(x):
                shear = .2*np.sqrt(b-3.*x)/u
                return np.sqrt(x)/(1.+x)*min(shear, 1./r)

            optimum = minimize_scalar(lambda x: -incoming(x), method="bounded",
                                      bounds=(0., b/3.), options={"xatol": 1.e-12*b})
            rate = transport.flux_limit(1., 1., r, random_enthalpy=b/2.,
                                        slip=-u, correlation=.2)
            assert_allclose(rate, -optimum.fun, rtol=1.e-6)

    def test_pressure_alone_bounds_the_ion_flux(self):
        limit = transport.flux_limit
        assert_allclose(limit(2., 4., [2., 5.]), [.25, .1])
        assert_allclose(limit(2., 4., 2., random_enthalpy=100.), .25)
        self.assertEqual(limit(2., 4., 0., random_enthalpy=0., slip=-1.), 0.)
        self.assertTrue(np.isinf(limit(2., 4., 0., random_enthalpy=0.)))
        with self.assertRaises(ValueError):
            limit(2., 4., 1., random_enthalpy=-1.)

    def test_opposite_demands(self):
        p, m = [.1, .9], np.array([.13, -.13])
        self.assertAlmostEqual(transport.minimum_variance([(p, m)]), .13**2/.09)
        w, v = transport.velocity_law([(p, m), (p, -m), (p, m)])
        assert_allclose(w[np.argsort(v)], [.1, .8, .1])
        assert_allclose(np.sort(v), [-1.3, 0., 1.3])

    def test_rare_and_absent_states(self):
        p, m = [0., 1.e-260, 1.], [0., 1.e-130, -1.e-130]
        assert_allclose(transport.minimum_variance([(p, m)]), 1.)
        for a, b in [([1., 0.], [-1., 1.]), ([.2, .3], [-1., 1.]), (p, [0., 1., 1.])]:
            with self.assertRaises(ValueError):
                transport.minimum_variance([(a, b)])
        x = [[1., 0., 0.], [1., 1.e-50, 0.]]
        _, rms = transport.layer_rms([0., 1.], [x], speed=1.)
        assert_allclose(rms, np.sqrt(.5e-50), atol=0.)

    def test_finite_supply(self):
        front, = shear.layers([1., 4.], 1., 2., cold=1., hot=4., slip=2., refine=4)
        origin = shear.react(front, [1., 0.], [0., 1.], 0., recycling=5.)
        charge = shear.react(front, [.1, .9], [.95, .05],
                             [[0., 0.], [49./front.time, 0.]], recycling=5.)
        y, v = transport.layer_rms(front.fraction, [origin.abundance], speed=.2)
        Y = (1.+5.*y)/6.
        # The closest points at the surface are only ~1e-12 apart.
        assert_allclose(v, .2*np.sqrt((1.-Y)/Y), rtol=1.e-4, atol=1.e-9)
        _, common = transport.layer_rms(front.fraction,
                                         [charge.abundance, origin.abundance], speed=.2)
        self.assertTrue(np.all(common >= v-1.e-10))

    def test_passive_marker(self):
        y = np.array([0., .3, .6, .6, 1.])
        x = np.column_stack((y, 1.-y))
        mid, v = transport.layer_rms(y, [x], speed=[1., 2., 3., 4.])
        assert_allclose(v, [1., 2., 4.]*np.sqrt((1.-mid)/mid), rtol=1.e-12)
        with self.assertRaises(ValueError):
            transport.layer_rms(y, [x*(1.+y[:, None])], 1.)

    def test_common_law_is_minimal_and_attainable(self):
        rng = np.random.default_rng(304)
        laws = []
        for n in (2, 3, 5, 8):
            p = rng.dirichlet(np.ones(n))
            v = rng.normal(size=n)
            laws.append((p, p*(v-p@v)))
        w, v = transport.velocity_law(laws)
        assert_allclose([w.sum(), w@v], [1., 0.], atol=1.e-13)

        # The positive-part expectation is piecewise linear. Check all bends.
        b = np.unique(np.concatenate([v, *[m/p for p, m in laws]]))
        targets = [np.maximum(m[:, None]-p[:, None]*b, 0.).sum(0) for p, m in laws]
        assert_allclose(w@np.maximum(v[:, None]-b, 0.), np.max(targets, 0), atol=1.e-13)

        # Find actual nonnegative joint probabilities for the labels and v.
        for p, m in laws:
            A = np.vstack([np.kron(np.eye(len(p)), np.ones(len(w))),
                           np.kron(np.eye(len(p)), v),
                           np.kron(np.ones(len(p)), np.eye(len(w)))])
            answer = linprog(np.zeros(A.shape[1]), A_eq=A, b_eq=np.r_[p, m, w])
            self.assertTrue(answer.success)
            assert_allclose(A@answer.x, np.r_[p, m, w], atol=1.e-8)


if __name__ == "__main__":
    unittest.main()
