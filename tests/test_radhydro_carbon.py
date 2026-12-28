"""Chemical limits, element inventories and published cloud tests."""
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad

from rincewind.radhydro import carbon as c, h2, lyman_werner as lw


class CarbonTests(unittest.TestCase):
    def test_molecular_shielding_through_a_front(self):
        # Resolve the surface independently by integration in log column.
        N, N0 = 2.e21, 5.e14
        def integrand(u):
            return lw.shielding(N0*np.expm1(u))*np.exp(u)
        integral = quad(integrand, 0., np.log1p(N/N0))[0]*N0/N
        assert_allclose(lw.shielding(0., step=N), integral, rtol=1.e-10)
        self.assertGreater(integral, 2*lw.shielding(N/2))
        # The dissociation count must be independent of the partition.
        edge = np.array([0., 1.e15, 1.e18, N])
        d = np.diff(edge)
        assert_allclose(d @ lw.shielding(edge[:-1], step=d)/N, integral)
        assert_allclose(lw.shielding(N, step=[0., 1.]), lw.shielding(N))
        with self.assertRaises(ValueError):
            lw.shielding(N, step=-1.)

    def test_shielding_on_one_ray(self):
        assert_allclose(c.shielding(0., 0., 0.), 1.)
        # Visser et al. Table 5 and geometric interpolation across a decade.
        pair, atom, co = c.shielding(1.e21, 1.e17, [1.e16, 10**16.5, 1.e17])
        assert_allclose(co, [.01907, np.sqrt(.01907*.004768), .004768])
        assert_allclose(atom, np.exp(-1.6-.28)/1.28)
        self.assertTrue(np.all(pair < 8.e-6))
        v = c.draine(1., 2., 1.e21, NCO=1.e16)
        assert_allclose(v.CO, 2.4e-10*np.exp(-7.76)*.01907)

    def test_gas_phase_carbon_recombination(self):
        x = c.State(Sip=0.)
        g = c.Gas(100., 1000., 0., 0., grains=0.)
        # The only electrons come from carbon. Recombination is quadratic.
        alpha = 1.887e-11
        t = np.array([0., .1, 1., 10.])/(alpha*g.nH*x.Cp)
        q = c.follow(x, t, lambda *_: (g, c.Light()))
        assert_allclose(q.Cp/x.Cp, 1./(1.+alpha*g.nH*x.Cp*t), rtol=.004)
        assert_allclose(q.Cp+q.C, x.Cp)

    def test_time_dependent_adsorption(self):
        x = c.State(Cp=0., CO=1.e-4, Sip=0.)
        g = c.Gas(20., 1.e4, 0., 0., grains=0.)
        t0 = 1.e12

        def sources(t, _):
            return g._replace(freeze=3*t/t0**2, release=t/t0**2), c.Light()

        t = t0*np.linspace(0., 2., 12)
        q = c.follow(x, t, sources, tol=1.e-9)
        assert_allclose(q.ice/x.CO, .75*(-np.expm1(-2*(t/t0)**2)), atol=2.e-8)
        assert_allclose(q.nuclei[2], x.CO)
        assert_allclose(q.nuclei[3], x.O+x.CO)

    def test_shielded_reference_cloud(self):
        # Gong's isothermal endpoint of the n=1000 example at N_H=9.94e21.
        # https://github.com/munan/pdr/tree/master/out_example_simple
        T = 17.463
        u = T/100
        R = 6.e-17*u**.5/(1+.4*u**.5+.2*u+.08*u*u)
        g = c.Gas(T, 1000., R, 2.e-16)
        q = c.follow(c.State(), [3.e15], lambda *_: (g, c.Light(habing=8.17e-5)))
        assert_allclose(q.H2, .49322, rtol=.001)
        assert_allclose(q.CO, 1.561e-4, rtol=.015)

    def test_oxygen_charge_transfer_branches(self):
        x = c.State(H=0., H2=.5, Cp=0., O=0., Op=1.e-4, Sip=0.)
        g = c.Gas(100., 120., 0., 0., grains=0.)
        dx = c.rates(x, g, c.Light())
        v = 1.6e-9*g.nH*x.Op*x.H2
        # H₂O⁺ either reacts with H₂ to make OH or recombines to return O.
        r = 3.e-10/(3.e-10 + 5.3e-7*x.Op)
        assert_allclose(np.array([dx.H, dx.Hp, dx.H2, dx.O, dx.Op, dx.OH])/v,
                        [2-r, 0., -1., 1-r, -1., r])

    def test_cosmic_rays_break_co_in_molecular_gas(self):
        R = h2.formation(50., 20., 1.e-21)
        x = c.State()
        co = []
        for z in (2.e-16, 3.e-15):
            g = c.Gas(50., 1000., R, z)
            q = c.follow(x, np.geomspace(1.e8, 3.e14, 10), lambda *_: (g, c.Light()))
            for a, b in zip(q.nuclei, x.nuclei):
                assert_allclose(a, b, rtol=1.e-8)
            self.assertGreater(q.H2[-1], .35)
            co.append(q.CO[-1]/x.Cp)
        self.assertGreater(co[0], .5)
        self.assertLess(co[1], co[0]/2)

    def test_input_limits(self):
        with self.assertRaises(ValueError):
            c.shielding(1.e21, 0., -1.)
        with self.assertRaises(ValueError):
            c.follow(c.State(H2=.5), [1.], None)
        with self.assertRaises(ValueError):
            c.follow(c.State(), [1.], lambda *_: (c.Gas(500., 1., 0., 0.), c.Light()))
