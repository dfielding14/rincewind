"""Check spherical loss-free inflow and the radius where it must end."""

import unittest

import numpy as np

from study.halo_adiabatic import AdiabaticInflow


class AdiabaticHalo(unittest.TestCase):
    def test_profile(self):
        R, vc = 6.e23, 1.5e7
        for a in (.2, 1., 10.):  # Either sign of B at the halo edge
            outer = [1.e-28, -.1*vc, 1.e-28*a*vc**2]
            f = AdiabaticInflow(R, vc, outer)
            np.testing.assert_allclose(f(R), outer, rtol=1.e-13)
            r = np.geomspace(f.rmin, R, 100)
            rho, v, p = f(r).T
            np.testing.assert_allclose(-4*np.pi*r**2*rho*v, f.mdot, rtol=1.e-13)
            np.testing.assert_allclose(p/rho**(5/3), f.entropy, rtol=1.e-13)
            b = .5*v**2 + 2.5*p/rho + vc**2*(np.log(r/R)-1)
            np.testing.assert_allclose(b, f.bernoulli, rtol=1.e-13)

            # Check the force balance away from the singular endpoint.
            x = r[5:-1]
            _, dv, dp = (f(x*np.exp(1.e-5))-f(x*np.exp(-1.e-5))).T / 2.e-5
            np.testing.assert_allclose(v[5:-1]*dv + dp/rho[5:-1], -vc**2, rtol=1.e-7)

    def test_sonic_endpoint(self):
        m = .04
        c = np.sqrt(2/(3 + m**2))
        f = AdiabaticInflow(1., 1., [1., -m*c, .6*c**2])
        self.assertAlmostEqual(f.bernoulli, 0.)
        x = f.rmin
        self.assertAlmostEqual(x*(1-np.log(x)), 4*np.sqrt(m)/(3+m**2))
        rho, v, p = f(x)
        self.assertAlmostEqual(v**2, (5/3)*p/rho)
        self.assertAlmostEqual(f.bernoulli_min(x), f.bernoulli)
        self.assertAlmostEqual(f.mdot_max(x), f.mdot)
        self.assertGreater(f.bernoulli_min(x/2), f.bernoulli)
        self.assertLess(f.mdot_max(x/2), f.mdot)
        with self.assertRaisesRegex(ValueError, "below rmin"):
            f(.99*x)
        with self.assertRaisesRegex(ValueError, "subsonic"):
            AdiabaticInflow(1., 1., [1., -2., .6])
