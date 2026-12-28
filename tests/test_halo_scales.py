"""Dimensional scales, abundance changes and travel through a steady halo."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.physics import GAMMA
from rincewind.radhydro import cooling_flow, hydrogen
from rincewind.radiation.atoms import M_H
from study.halo_budget import halo_budget
from study.halo_scales import FB, G, GYR, KPC, MSUN, YEAR, Halo, scaled_plasma


class HaloTests(unittest.TestCase):
    def test_mass_time_and_potential(self):
        h = Halo(1.e12)
        assert_allclose([h.r200/KPC, h.v200/1.e5, h.age/GYR], [211.55, 142.59, 13.80],
                        rtol=3.e-4)
        assert_allclose(h.baryon_rate*YEAR/MSUN, 46.1*FB)
        h = Halo(5.e11, 2.)
        critical = 3*h.hubble**2/(8*np.pi*G)
        assert_allclose(h.mass/(4*np.pi*h.r200**3/3), 200*critical)
        assert_allclose(h.r200/h.v200, h.dynamical_time)
        assert_allclose(h.growth_time*h.baryon_rate, FB*h.mass)
        step = 1.e-6
        lo, hi = [Halo(h.mass_msun, h.redshift + s*step) for s in [-1., 1.]]
        assert_allclose((hi.age-lo.age)/(2*step), -1/((1+h.redshift)*h.hubble))
        r = h.r200*np.array([.01, 1., 2.])
        slope = (h.potential(r*np.exp(step)) - h.potential(r*np.exp(-step)))/(2*step)
        assert_allclose(slope, h.v200**2*np.array([1., 1., .5]), rtol=5.e-7)

    def test_scale_only_metals(self):
        # A table with H, He and C. Inert rates suffice for counting nuclei.
        table = dict(Z=[1, 2, 6], abundance=np.array([1., .08, .001]),
                     atomic_weight=[1., 4., 12.], energy=[100.], logT=[4., 6.],
                     threshold=[10., 0., 10., 20., 0., 10., 20., 30., 40., 50., 60., 0.],
                     impact=np.zeros((2, 12)), recombination=np.zeros((2, 12)),
                     sigma=np.zeros((12, 1)), emission=np.zeros((2, 12, 2)),
                     cx_bad=None)
        net = scaled_plasma(table, .3)
        assert_allclose(net.nuclei/net.nuclei[0], [1., .08, .0003])
        assert_allclose(M_H*(net.nuclei @ net.atomic_weight), 1.)
        assert_allclose(table["abundance"], [1., .08, .001])
        self.assertIsNone(net.exchange)

    def test_local_and_enclosed_gas(self):
        h = Halo(1.e12)
        r = np.linspace(.5*h.r200, h.r200, 15)
        # Gas exceeds the local total density while fitting inside the total mass.
        rho = 1.2*h.mass/(4*np.pi*h.r200*r**2)
        u = np.full_like(r, h.v200)
        b = halo_budget(h, r, np.column_stack((rho, -u, rho*u**2/GAMMA)))
        assert_allclose(b["shell_fraction"], 1.2)
        assert_allclose(b["enclosed_fraction"][-1], .6)
        assert_allclose(b["budget_fraction"][-1], .6/FB)
        assert_allclose(b["travel_time"], (r-r[0])/u)
        assert_allclose(b["sound_time"], b["travel_time"])
        assert_allclose(b["signal_time"], .5*b["travel_time"])

    def test_equal_circular_speed(self):
        h = Halo(1.e12)
        factor = h.hubble/Halo(h.mass_msun, 2.).hubble
        other = Halo(h.mass_msun*factor, 2.)
        assert_allclose(other.v200, h.v200)
        plasma = hydrogen()
        x = np.geomspace(.0005, 1., 125)

        def solve(halo):
            r = halo.r200*x
            flow, rate = cooling_flow(r[0], r[-1], halo.v200, .01*r[-1], plasma)
            b = halo_budget(halo, r, flow(r))
            assert_allclose(b["gas_mass"], rate*b["travel_time"], rtol=2.e-14)
            return rate, b

        rate, b = solve(h)
        new_rate, new = solve(other)
        assert_allclose(new_rate, rate*factor)
        assert_allclose(new["gas_mass"], b["gas_mass"]*factor**2)
        assert_allclose(new["travel_time"], b["travel_time"]*factor)

    def test_bad_inputs(self):
        for mass, z in [(0., 0.), (1.e12, -1.), (np.inf, 1.), (1.e12, np.nan)]:
            with self.assertRaises(ValueError):
                Halo(mass, z)
        h = Halo(1.e12)
        with self.assertRaises(ValueError):
            h.potential(0.)
        with self.assertRaises(ValueError):
            scaled_plasma({}, -1.)
        q = np.array([[1., -1., 1.], [1., -1., 1.]])
        for r, states in [([1., 2*h.r200], q), ([2., 1.], q), ([1., 2.], -q),
                          ([1., 2.], q[:1]), ([1., 2.], q*0.)]:
            with self.assertRaises(ValueError):
                halo_budget(h, r, states)


if __name__ == "__main__":
    unittest.main()
