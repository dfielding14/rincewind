"""Conservation in radius transport with independently carried projected area."""

import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from dust_inputs import plasma
from rincewind import dust
from rincewind.radiation.atoms import EV, K_B

translate = jax.jit(dust.sizes.translate)
react = jax.jit(dust.react)


def total(field):
    """Sum over sizes, keeping graphite and silicate separate."""
    return np.asarray(field).reshape(2, -1).sum(axis=-1)


class GrainArea(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = plasma()
        cls.m = dust.mixture(cls.net, sizes=[1.e-6, 2.e-6, 4.e-6],
                             mixing=True, track_area=True)

    def test_mrn_seed_moments(self):
        n = self.net
        x = (n.electrons == 0.).astype(float)
        _, old = dust.seed(dust.mixture(n), n, x)
        lo, hi = 5.e-7, 2.5e-5
        for bins, small in ((4, 0), (8, 2)):
            m = dust.mixture(n, sizes=bins, small_bins=small, mixing=True, track_area=True)
            ions, g = jax.jit(dust.seed)(m, n, x)
            assert_array_equal(g.mass[m.size <= lo], 0.)
            assert_allclose(m.edges[-1], hi)
            assert_allclose(total(g.mass), total(old.mass), rtol=1.e-14)
            assert_allclose(ions @ n.members+dust.solid(m, n, g), 1., rtol=1.e-14)
            # For dn/da ∝ a^-3.5, the area-weighted mean radius
            # over the whole distribution is the geometric mean of the limits.
            volume = total(g.mass/m.density)
            assert_allclose(.75*volume/total(g.area), np.sqrt(lo*hi), rtol=1.e-14)
            cube = 5.*(np.sqrt(hi)-np.sqrt(lo))/(lo**-2.5-hi**-2.5)
            assert_allclose(.75*volume/total(g.number), np.pi*cube, rtol=1.e-14)

        # For 50 nm of erosion, compare with the integrals in docs/grain-area.md.
        _, end = jax.jit(dust.erode)(m, n, ions, g, 5.e-6)
        assert_allclose(total(end.mass)/total(g.mass), .15201, rtol=.001)
        assert_allclose(total(end.area)/total(g.area), .05236, rtol=.002)
        assert_allclose(total(end.number)/total(g.number), .003106, rtol=.03)

    def test_requires_fixed_bins(self):
        with self.assertRaisesRegex(ValueError, "mixing"):
            dust.mixture(self.net, track_area=True)
        with self.assertRaisesRegex(ValueError, "two bins"):
            dust.mixture(self.net, sizes=[1.e-6], mixing=True, track_area=True)

    def test_single_radius_shift(self):
        m = self.m
        unit = (4*np.pi/3)*m.density
        g = dust.grains(m, unit*m.size**3)
        self.assertIsInstance(g, dust.AreaState)
        assert_allclose(g.area, np.pi*m.size**2)
        for a, b in zip(translate(m, g, 0.), g):
            assert_array_equal(a, b)
        # Vaporize the first grains, shrink the second into the first bin
        # and grow the largest past the upper edge.
        end = translate(m, g, 1.e-6*np.tile([-1.1, -1.25, 8.], 2))
        r = 1.e-6*np.tile([.75, 0., 12.], 2)
        assert_allclose(end.number, r > 0.)
        assert_allclose(end.area, np.pi*r**2, rtol=1.e-13)
        assert_allclose(end.mass, unit*r**3, rtol=1.e-13)

    def test_mixture_and_growth_into_last_bin(self):
        m = self.m
        unit = (4*np.pi/3)*m.density
        lo = np.tile(m.edges[:-1], 2)
        a = lo+.2*(m.size-lo)
        b = lo+.9*(m.size-lo)
        g = dust.grains(m, unit*a**3, a)
        h = dust.grains(m, unit*b**3, b)
        mixed = jax.tree.map(lambda x, y: .3*x+.7*y, g, h)
        r, area = jax.jit(dust.surface)(m, mixed)
        assert_allclose(area, np.pi*(.3*a**2+.7*b**2), rtol=1.e-13)
        assert_allclose(r*area, np.pi*mixed.mass/unit, rtol=1.e-13)
        # A second shift tests the mixture of oversized grains in the last bin.
        for d in (5.e-6, 1.e-6):
            first, second, third = jax.jit(dust.sizes.moments)(m, mixed)
            n = mixed.number
            assert_allclose(np.pi*n*second, mixed.area, rtol=1.e-13)
            assert_allclose(unit*n*third, mixed.mass, rtol=1.e-13)
            self.assertTrue(np.all(n*first**2 <= n*second*(1.+1.e-13)))
            self.assertTrue(np.all(n*second**2 <= n*first*third*(1.+1.e-13)))
            end = translate(m, mixed, d)
            assert_allclose(total(end.number), total(n), rtol=1.e-13)
            area = mixed.area+np.pi*n*d*(2*first+d)
            mass = mixed.mass+unit*n*d*(3*second+3*d*first+d*d)
            assert_allclose(total(end.area), total(area), rtol=1.e-12)
            assert_allclose(total(end.mass), total(mass), rtol=1.e-12)
            mixed = end

    def test_small_shrinkage_preserves_first_bin_count(self):
        m = self.m
        h = m.edges[1]
        n = (m.size == h)*np.where(m.material == 0, 1., 1.e-80)
        # An artificial atom at zero in either mixture would cause a
        # finite jump in count for an arbitrarily small loss of radius.
        for lo, hi in ((.1, .9), (.05, .35)):
            a, b = h*lo, h*hi
            mass = (4*np.pi/3)*m.density*n*(a**3+b**3)/2
            g = dust.AreaState(mass, n, np.pi*n*(a**2+b**2)/2)
            end = translate(m, g, -1.e-10*h)
            for moved, initial in zip(end, g):
                assert_allclose(total(moved), total(initial), rtol=1.e-8)

    def test_erosion_of_quadratic_distribution(self):
        m = self.m
        h = m.edges[1]
        n = (m.size == h).astype(float)
        a = np.pi*n*h**2
        mass = (4*np.pi/3)*m.density*n*h**3
        g = dust.AreaState(mass/2, n, 3*a/5)
        end = translate(m, g, -h/2)
        # Integrate 3*x**2 * (x-1/2)**p from 1/2 to 1, with x = radius/h.
        assert_allclose(end.number, 7*n/8, rtol=1.e-12)
        assert_allclose(end.area, 31*a/320, rtol=1.e-12)
        assert_allclose(end.mass, 49*mass/1280, rtol=1.e-12)

    def test_closed_box_growth_and_neutral_return(self):
        n, m = self.net, self.m
        ions = 1.e35*(n.electrons == n.weight)
        gas, g = dust.seed(m, n, ions, .001)
        x, grown, energy = react(m, n, gas, g, 1.e16, 1.e3, 100., 1.)
        self.assertTrue(np.all(total(grown.area) > total(g.area)))
        assert_allclose(total(grown.number), total(g.number), rtol=1.e-12)
        assert_allclose(x @ n.binding+energy, gas @ n.binding, rtol=1.e-13)
        y, eroded = jax.jit(dust.erode)(m, n, x, grown, m.edges[1])
        self.assertTrue(np.all(total(eroded.area) < total(grown.area)))
        assert_array_equal(y[n.electrons > 0.], x[n.electrons > 0.])
        for atoms, solids in ((x, grown), (y, eroded)):
            assert_allclose(atoms @ n.members+dust.solid(m, n, solids),
                            ions @ n.members, rtol=1.e-12)

    def test_focusing_in_dark_neutral_gas(self):
        # A trace ion feels the polarization of neutral grains. Its
        # enhancement averaged over the area of the MRN law is analytic.
        n = self.net
        m = dust.mixture(n, sizes=8, mixing=True, track_area=True)
        m = dust.charged(m, n, neutral=.01, ion=.01)
        x, g = dust.seed(m, n, (n.electrons == 0.).astype(float))
        loss = jax.jit(dust.impacts)
        neutral, ion = loss(m, n, x, g, 1.e4, 80., 0.)
        mean = .5*(1/np.sqrt(5.e-7) + 1/np.sqrt(2.5e-5))
        exact = 1.+np.sqrt(.5*np.pi*14.4e-8*EV/(K_B*80.))*mean
        assert_allclose(ion.sum()/neutral.sum(), exact, rtol=.0002)
        # With light and no supply of electrons the model blocks ions.
        assert_array_equal(loss(m, n, x, g, 1.e4, 80., 1.e7)[1], 0.)

    def test_impact_rates_at_shared_edges(self):
        n = self.net
        m = dust.charged(self.m, n, neutral=.01, ion=.01)
        ions = (n.electrons == 0.).astype(float)
        ions[2:4] = .5
        x, fresh = dust.seed(m, n, ions)
        outer = m.size == m.size.max()
        resident = dust.grains(m, fresh.mass, np.where(outer, 4., .6)*m.size)
        edge = dust.grains(m, fresh.mass*(~outer))
        loss = jax.jit(dust.impacts)

        def rates(shift):
            grains = jax.tree.map(lambda u, v: u+np.roll(v, shift), resident, edge)
            return np.asarray(loss(m, n, x, grains, 1.e4, 80., 1.e7)).sum(-1)

        # Put identical edge grains on either side of each boundary.
        # The other grains, including oversized grains, stay in place.
        self.assertTrue(np.all(rates(0) > 0.))
        assert_allclose(rates(0), rates(1), rtol=1.e-12)

    def test_small_ion_selective_deposit(self):
        n = self.net
        m = dust.charged(self.m, n, neutral=0., ion=1.)
        ions = 1.e35*(n.electrons == 0.)
        ions[2:4] = 5.e34  # Equal neutral and singly ionized carbon.
        x, g = dust.seed(m, n, ions)
        _, rate = jax.jit(dust.impacts)(m, n, x, g, 1.e4, 80., 0.)
        dt = 1.e-8/rate.sum()
        y, end, _ = react(m, n, x, g, dt, 1.e4, 80., 1., flux=0.)
        loss = -x[3]*np.expm1(-1.e-8)
        assert_allclose(y[2:4], [x[2], x[3]-loss], rtol=1.e-13)
        added = loss*n.weight[3]*m.atomic_mass[1]*rate/rate.sum()
        carbon = m.material == 0
        expected = g.area[carbon]*(1.+added/g.mass[carbon])**(2./3.)
        assert_allclose(total(end.area)[0], expected.sum(), rtol=1.e-13)
        assert_allclose(total(end.number), total(g.number), rtol=1.e-13)
        assert_allclose(y @ n.members+dust.solid(m, n, end),
                        ions @ n.members, rtol=1.e-13)
