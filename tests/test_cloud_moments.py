"""Material-sorted velocities and kinetic energy in a Lagrangian cloud."""
from math import exp, factorial, log, sqrt
import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.cloud_moments import CloudEnsemble


class CaptureTests(unittest.TestCase):
    def test_joint_distribution(self):
        # Enumerate two independent Poisson processes instead of using the
        # moment equations. Each contributes half the acquired mass.
        n = np.arange(30)
        depth = log(1.6)

        def events(x):
            rate = .5*depth/x
            weight = exp(-rate)*rate**n/np.array([float(factorial(i)) for i in n])
            return (1.-x)**n, weight

        x, a = events(.1)
        y, b = events(.5)
        c, p = np.outer(x, y).ravel(), np.outer(a, b).ravel()
        u = 5.-7.*c
        initial = CloudEnsemble.uniform(2., -2., (1., 0.))
        new, heat = initial.capture(1.2, 5., .3, variance=.04, labels=(0., 1.))
        self.assertGreater(heat, 0.)
        for index, tracer in [(0, c), (1, 1.-c), (None, 1.)]:
            weight = p*tracer
            v = np.average(u, weights=weight)
            s = sqrt(np.average((u-v)**2, weights=weight))
            assert_allclose(new.line(index), [3.2*weight.sum(), v, s], atol=1.e-13)

    def test_budgets_in_changing_wind(self):
        rng = np.random.default_rng(219)
        cloud = CloudEnsemble.uniform(3., -.2, (1., .04))
        for _ in range(30):
            speed = rng.normal()
            labels = rng.random(2)
            donor = np.append(labels, speed)
            energy = cloud.kinetic + .5*5.*speed**2
            passive = cloud.mass*cloud.mean + 5.*donor
            m = rng.uniform(0., 1.)
            cloud, q = cloud.capture(m, speed, rng.random(), labels=labels)
            cloud, donor[-1], h = cloud.push(speed, 1.5, wind_mass=5.-m)
            cloud, loss = cloud.stir(.1)
            assert_allclose(cloud.kinetic+.5*(5.-m)*donor[-1]**2+q+h+loss, energy)
            assert_allclose(cloud.mass*cloud.mean+(5.-m)*donor, passive, atol=1.e-14)
            self.assertGreaterEqual(min(q, h, loss), 0.)
            self.assertGreaterEqual(np.linalg.eigvalsh(cloud.covariance)[0], -1.e-14)

    def test_splitting(self):
        cloud, _ = CloudEnsemble.uniform(1., 2.).capture(.3, 3., .25)
        for x in [0., .4, 1.]:
            full, q = cloud.capture(2., 5., x)
            mid, a = cloud.capture(1., 5., x)
            end, b = mid.capture(1., 5., x)
            assert_allclose(end.third, full.third, atol=1.e-14)
            assert_allclose(end.line(0), full.line(0))
            assert_allclose(a+b, q)
            if x == 1.:
                self.assertEqual(q, 0.)
        full, u, q = cloud.push(-2., 1., wind_mass=.75)
        mid, v, a = cloud.push(-2., .5, wind_mass=.75)
        end, w, b = mid.push(v, .5, wind_mass=.75)
        assert_allclose(end.third, full.third, atol=1.e-14)
        assert_allclose([w, a+b], [u, q])

    def test_drag_on_a_fast_head(self):
        cloud = CloudEnsemble.uniform(1., 10.)
        mixed, _ = cloud.capture(1., 0., 1.)
        end, v, q = mixed.push(7., 1., wind_mass=1.)
        self.assertLess(end.line().velocity, 5.)
        self.assertGreater(v, 7.)
        self.assertGreater(q, 0.)

    def test_limits(self):
        start = CloudEnsemble.uniform(1., 1.)
        end, q = start.capture(1.e-12, 0., .5)
        assert_allclose(q, .25e-12)
        mixed, heat = end.stir(np.inf)
        self.assertEqual(mixed.line().sigma, 0.)
        assert_allclose(heat, .25e-12)
        self.assertTrue(np.isnan(CloudEnsemble.uniform(1., 2., [0.]).line(0).velocity))
        with self.assertRaises(ValueError):
            start.capture(.1, 1., .5, variance=.26)
        with self.assertRaises(ValueError):
            start.capture(.1, 1., .1, labels=[0., 0.])
        with self.assertRaises(ValueError):
            start.line(-1)
