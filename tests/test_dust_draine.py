"""Spherical grain normalization, interpolation and optional published grids."""

import gzip
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from numpy.testing import assert_allclose

from rincewind.dust.draine import optics_table

HC = 6.62607015e-27 * 2.99792458e10  # erg cm


class TestOpticsTable(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        for name, material, scale in [("Gra", "Graphite", 1),
                                      ("suvSil", "Astronomical silicate, smoothed UV", 3)]:
            with gzip.open(self.path / f"{name}_81.gz", "wt") as f:
                print(f"test\n{material}\ntest\n2 = NRAD\n2 = NWAV", file=f)
                for a in (1, 4):
                    print(f"\n{a} = radius(micron)\nw(micron) Q_abs Q_sca g=<cos>", file=f)
                    for w, g in [(4, -0.2), (1, 1.)]:
                        print(w, scale*a/w, (a/w)**4, g, file=f)

    def test_interpolation_and_momentum(self):
        a = np.array([1., 2., 4.])[:, None, None]
        w = np.array([1., 4., 2.])  # arbitrary group order
        rho = np.array([2., 3.])
        t = optics_table(self.path, HC / (w*1.e-4), size=a.ravel()*1.e-4, density=rho)
        area = 0.75 / (a*1.e-4*rho[:, None])
        assert_allclose(t.absorption, area * np.array([1, 3])[:, None] * a/w)
        assert_allclose(t.scattering, area * (a/w)**4)
        assert_allclose(t.transport, t.scattering * [0., 1.2, 0.6])

    def test_bounds_and_materials(self):
        with self.assertRaises(ValueError):
            optics_table(self.path, HC/1.e-5)
        with self.assertRaises(ValueError):
            optics_table(self.path, HC/2.e-4, size=[0.5e-4, 2.e-4])
        (self.path / "suvSil_81.gz").write_bytes((self.path / "Gra_81.gz").read_bytes())
        with self.assertRaisesRegex(ValueError, "silicate"):
            optics_table(self.path, HC/2.e-4)


@unittest.skipUnless(os.getenv("RINCEWIND_DRAINE"), "Set RINCEWIND_DRAINE to the table directory")
class TestPublishedOptics(unittest.TestCase):
    def test_published_nodes(self):
        # Radius 0.1 μm at 10 μm, 100 nm and 1 nm.
        photon = HC / (np.array([10., 0.1, 0.001])*1.e-4)
        t = optics_table(os.environ["RINCEWIND_DRAINE"], photon)
        self.assertEqual(t.absorption.shape, (81, 2, 3))
        assert_allclose(t.size[[0, 40, -1]], [1.e-7, 1.e-5, 1.e-3])
        area = 0.75 / (1.e-5 * np.array([2.2, 3.8])[:, None])
        assert_allclose(t.absorption[40]/area, [[0.01032, 1.108, 0.03899], [0.129, 1.202, 0.149]])
        assert_allclose(t.scattering[40]/area, [[3.123e-5, 1.508, 0.07811], [1.83e-5, 1.328, 0.1396]])
        assert_allclose(t.transport[40]/t.scattering[40], [[0.99872, 0.239, 0.], [0.999401, 0.178, 0.]])

    def test_planck_absorption(self):
        # Independent <Q_abs>/a columns in planck_Gra.gz and planck_suvSil.gz.
        photon = HC / np.geomspace(0.1, 1.e-7, 1201)
        t = optics_table(os.environ["RINCEWIND_DRAINE"], photon, size=1.e-5)
        x = photon[:, None] / (1.380649e-16 * np.array([100., 39810.]))
        weight = x**4 * np.exp(-x) / (-np.expm1(-x))
        weight *= np.log(photon[1]/photon[0]) * 15/np.pi**4
        weight[[0, -1]] *= 0.5
        q_per_micron = 1.e-4 * np.array([2.2, 3.8])[:, None] * t.absorption[0] / 0.75
        assert_allclose(q_per_micron @ weight, [[0.06815, 11.15], [0.1381, 10.26]], rtol=0.002)

    def test_eroded_ionizing_opacity(self):
        from dust_inputs import plasma
        from rincewind.dust import grains, mixture
        from rincewind.dust.optics import cohort_opacities
        from rincewind.radiation import spectra
        from rincewind.radiation.atoms import EV

        bins = np.geomspace(13.6, 100., 129)
        net = plasma(spectra.centers(bins)*EV)
        t = optics_table(os.environ["RINCEWIND_DRAINE"], net.photon)
        m = mixture(net, sizes=16, depletion=1., optics=t)
        # Compare with the continuous size integral in docs/dust-tables.md.
        a = np.maximum(m.size - np.array([0., 2.e-6])[:, None], 0.)
        mass = m.seed_weight*(a/m.size)**3
        q = cohort_opacities(m, grains(m, mass, size=a))
        flux = net.photon * spectra.blackbody(bins, 4.e4, 1.)
        assert_allclose(mass[1].sum()/mass[0].sum(), 0.38273, rtol=0.001)
        for area, ref in [(q.absorption, [0.12836, 0.14982]),
                          (q.absorption + q.transport, [0.13440, 0.15200])]:
            y = (np.asarray(area) @ flux).reshape(2, 2, 16).sum(axis=-1)
            assert_allclose(y[1]/y[0], ref, rtol=0.005)
