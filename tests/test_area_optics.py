"""Seed opacities, moment realizability and rebinning of boundary grains."""

import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose

from dust_inputs import plasma
from rincewind import dust
from rincewind.dust import area_optics as optics
from rincewind.dust.optics import cohort_opacities
from rincewind.radiation.atoms import EV

opacity = jax.jit(dust.opacities)
resolved = jax.jit(cohort_opacities)


class AreaOptics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = plasma(EV*np.array([6.32, 10.81, 13.59]))
        cls.m = dust.mixture(cls.net, mixing=True, track_area=True)

    def test_moment_domain(self):
        # At fixed grain count and volume, endpoint grains minimize
        # the area. Concentrating all grains at one size maximizes it.
        lo, hi = self.m.edges[:-1], self.m.edges[1:]
        t = np.linspace(0., 1., 65)[:, None]
        v = (1.-t)*lo**3+t*hi**3
        bottom = (1.-t)*lo**2+t*hi**2
        f = np.linspace(0., 1., 17)[:, None, None]
        s = bottom+f*(np.cbrt(v)**2-bottom)
        w = jax.jit(optics._weights)(lo, hi, np.ones_like(s), s, v)
        self.assertGreaterEqual(w.min(), 0.)
        assert_allclose(w.sum(-1), 1., rtol=1.e-14)

    def test_boundary_transfers(self):
        m = self.m
        rng = np.random.default_rng(832)
        lo = np.tile(m.edges[:-1], 2)
        a = lo+(m.size-lo)*rng.random((12, len(m.size)))
        a[::2, m.size == m.size.max()] *= 4.  # oversized grains
        unit = (4.*np.pi/3.)*m.density
        fields = (unit*a**3, np.ones_like(a), np.pi*a*a)
        n = rng.random(a.shape)*(m.size != m.size.max())
        edge = (n*unit*m.size**3, n, n*np.pi*m.size**2)
        # Assign the *same* edge particles to one bin or its neighbor.
        def state(offset):
            return dust.AreaState(*(x+np.roll(y, offset, axis=-1)
                                    for x, y in zip(fields, edge)))
        before = opacity(m, state(0))
        after = opacity(m, state(1))
        assert_allclose(before, after, rtol=1.e-12, atol=0.)
        self.assertTrue(np.all(after.transport <= 2.*after.scattering))
        self.assertGreaterEqual(np.min(after), 0.)
        selected = np.array([2, 0])
        split = np.asarray(resolved(m, state(0), selected))
        assert_allclose(split.sum(-2), np.asarray(before)[..., selected], rtol=1.e-13)

    def test_single_material_and_optical_radius(self):
        # Constant mass coefficients above 0.1 micron. Smaller grains
        # have scattering per mass proportional to their volume.
        cross = 1.+np.arange(6.).reshape(1, 2, 3)
        grid = np.array([1.e-5])
        table = dust.Optics(grid, cross, cross, cross*np.arange(3.))
        for k in (0, 1):
            elements = np.asarray(self.net.nuclei).copy()
            elements[2-k] = 0.  # remove O for graphite or C for olivine
            net = self.net._replace(nuclei=elements)
            m = dust.mixture(net, mixing=True, track_area=True, optics=table)
            r = m.size.copy()
            r[-1] *= 3.
            g = dust.grains(m, m.seed_weight, r)
            weight = np.minimum(r/grid[0], 1.)**3
            areas = opacity(m, g)
            assert_allclose(areas.absorption, g.mass.sum()*cross[0, k])
            assert_allclose(areas.scattering, (g.mass @ weight)*cross[0, k])
            assert_allclose(areas.transport, areas.scattering*np.arange(3.))

    def test_continuous_mrn_absorption(self):
        m = self.m
        edge = np.r_[5.e-7, m.edges[1:-1], 2.5e-5]
        def moment(p):
            return np.tile(np.diff(edge**(p-2.5))/(p-2.5), 2)
        g = dust.AreaState((4.*np.pi/3.)*m.density*moment(3), moment(0),
                           np.pi*moment(2))
        # Integrate the same table independently. MRN mass per d(sqrt(a))
        # is constant between 0.005 and 0.25 microns.
        x = np.linspace(np.sqrt(edge[0]), np.sqrt(edge[-1]), 4097)
        r = (.5*(x[:-1]+x[1:]))**2
        pred = np.asarray(resolved(m, g).absorption)
        for k in (0, 1):
            ref = [np.interp(np.log(r), np.log(m.optics.size), values).mean()
                   for values in m.optics.absorption[:, k].T]
            take = m.material == k
            assert_allclose(pred[take].sum(0)/g.mass[take].sum(), ref, rtol=.01)


if __name__ == '__main__':
    unittest.main()
