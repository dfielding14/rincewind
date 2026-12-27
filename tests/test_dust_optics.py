"""Sphere efficiencies, spectral features and areas of evolving grain cohorts."""

import os
from pathlib import Path
import unittest

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from dust_inputs import plasma
from rincewind.dust.model import grains, mixture
from rincewind.dust.optics import DENSITY, Optics, _mie, cohort_opacities, default_optics, opacities
from rincewind.radiation.atoms import EV


class GrainOptics(unittest.TestCase):
    def test_wiscombe(self):
        # Wiscombe's absorbing spheres, tabulated by Prahl §§205–206.
        for x, m, qs, g in [(1, 1.5+1j, .6634538, .192136),
                            (100, 1.5+1j, 1.283697, .850252),
                            (10000, 1.5+1j, 1.236574, .846310),
                            (1, 10+10j, 2.049405, -.110664)]:
            _, scattering, transport = _mie(x, m)
            assert_allclose([scattering, 1-transport/scattering], [qs, g], atol=5.e-7)

    def test_rayleigh_limit(self):
        x, m = 1.e-5, 1.6+.03j
        f = (m*m-1)/(m*m+2)
        scattering = (8./3)*x**4*abs(f)**2
        assert_allclose(_mie(x, m), [4*x*f.imag, scattering, scattering], rtol=1.e-9)

    def test_draine_spheres(self):
        # Gra_81 and suvSil_81 at a=0.1 μm and λ=10, 1, 0.1 μm,
        # converted to cm²/g using 2.2 and 3.8 g/cm³.
        t = default_optics(EV*1.239842/np.array([10., 1., .1]), size=1.e-5)
        assert_allclose(t.absorption[0], [[352, 25360, 37773], [2546, 872, 23724]], rtol=.07)
        assert_allclose(t.scattering[0], [[1.065, 12051, 51409], [.3612, 1174, 26211]], rtol=.10)
        assert_allclose(t.transport[0], [[1.063, 11245, 12287], [.3610, 1077, 4665]], rtol=.10)

    def test_material_features_and_size(self):
        e = [.09, .128, .17, 4.5, 5.7, 7., 280., 288., 530., 542.]
        t = default_optics(EV*np.array(e), size=[1.e-6, 1.e-5])
        carbon, silicate = t.absorption[0]
        self.assertGreater(silicate[1], 4*max(silicate[0], silicate[2]))  # 9.7 μm
        self.assertGreater(carbon[4], 2*max(carbon[3], carbon[5]))        # 2175 Å
        self.assertGreater(carbon[7], 10*carbon[6])                      # C K edge
        self.assertGreater(silicate[9], 2*silicate[8])                    # O K edge
        self.assertGreater(carbon[4], 8*t.absorption[1, 0, 4])
        assert_allclose(t.scattering[1, 1, :3]/t.scattering[0, 1, :3], 1000., rtol=.01)

    def test_thin_xray_grains(self):
        # NIST elemental mass attenuation coefficients at 1 and 2 keV.
        # Photoabsorption dominates the atomic attenuation at both energies.
        elements = np.array([[4590., 694.9], [922.5, 1932.], [1570., 2777.], [9085., 1626.]])
        olivine = np.array([64, 24, 28, 56]) @ elements / 172
        t = default_optics(EV*np.array([1000., 2000.]), size=[1.e-6, 1.e-5])
        assert_allclose(t.absorption[0], [[2211., 302.6], olivine], rtol=.03)
        self.assertTrue(np.all((t.transport[1] > 0) & (t.transport[1] < 1.e-4*t.scattering[1])))

    def test_evolving_cohort_areas(self):
        a = np.array([1.e-6, 4.e-6])
        v = np.arange(16.).reshape(2, 2, 4)
        m = mixture(plasma(), sizes=a, optics=Optics(a, v, 2*v, .5*v))
        dust = grains(m, np.array([[1., 2., 3., 4.], [0., 0., 0., 0.]]),
                      size=np.array([.5, 2., 4., 8.])*1.e-6)
        # Below, halfway in log radius, at, and above the last knot.
        expected = np.stack([v[0, 0], v[:, 0].sum(axis=0), 3*v[1, 1], 4*v[1, 1]])
        area = jax.jit(opacities)(m, dust)
        selected = jax.jit(cohort_opacities)(m, dust, np.array([2, 0]))
        assert_allclose(area.absorption[0], expected.sum(axis=0))
        assert_allclose(selected.absorption[0], expected[:, [2, 0]])
        expected[0] *= .5**3
        assert_allclose(area.scattering[0], 2*expected.sum(axis=0))
        assert_allclose(area.transport[0], .5*expected.sum(axis=0))
        for v in area:
            assert_array_equal(v[1], 0.)

    def test_invalid_table_inputs(self):
        for x in (0., np.nan, [], 2.e4*EV):
            with self.assertRaises(ValueError):
                default_optics(x)
        for kw in (dict(size=[1.e-5, 1.e-5]), dict(size=-1.), dict(density=[1., 0.])):
            with self.assertRaises(ValueError):
                default_optics(EV, **kw)

    @unittest.skipUnless(os.getenv("RINCEWIND_DRAINE_INDEX"), "Need Draine (2003) index files")
    def test_dielectric_fit(self):
        folder = Path(os.environ["RINCEWIND_DRAINE_INDEX"])

        def read(name):
            f = folder / ("callindex.out_" + name)
            wave, delta, k = np.loadtxt(f, skiprows=5, usecols=(0, 3, 4)).T[:, 1:-1]
            return 1.23984/wave, 1 + delta + 1j*k

        grid = default_optics(EV).size
        hc = 6.62607015e-27 * 2.99792458e10  # erg cm
        for um in (.01, .10):
            a = um*1.e-4
            hi = np.searchsorted(grid, a)
            carbon = [read(f"C{axis}D03_{um:.2f}") for axis in ("pa", "pe")]
            for k, tables in enumerate((carbon, [read("silD03")])):
                native = np.unique(np.concatenate([e for e, _ in tables]))
                native = native[(native >= 1.e-4) & (native <= 1.e4)]
                for e, limit in [(np.geomspace(.001, 1000., 601), .04), (native, .09)]:
                    t = default_optics(e*EV, size=grid[hi-1:hi+1])
                    m = mixture(plasma(e*EV), sizes=[a], optics=t)
                    area = cohort_opacities(m, grains(m, 1.))
                    fitted = np.asarray(area)[:, k].T

                    x = (2*np.pi*a*EV/hc)*e
                    branches = []
                    for E, index in tables:
                        index = np.interp(np.log(e), np.log(E), index)
                        branches.append([_mie(y, n) for y, n in zip(x, index)])
                    true = np.average(branches, axis=0, weights=[1, 2] if k == 0 else [1])
                    true *= .75/(a*DENSITY[k])
                    assert_allclose(fitted, true, rtol=.22)
                    error = abs((fitted[:, 0]+fitted[:, 2])/(true[:, 0]+true[:, 2]) - 1)
                    self.assertLess(np.percentile(error, 95), limit)
