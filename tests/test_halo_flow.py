"""Matched halo switches, initial pressure, conservation and disk output."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind.radhydro import hydrogen
from study.halo_flow import build, halo_grid, incident, run, snapshot
from study.halo_scales import Halo


class CoolingHalo(unittest.TestCase):
    def test_mesh(self):
        x = halo_grid(.05, 1., 100., 256)
        assert_array_equal(x[[0, -1]], [.05, 100.])
        self.assertTrue(np.all(np.diff(x) > 0.))
        self.assertLess(np.diff(x)[np.searchsorted(x, .45)], .006)
        assert_allclose(halo_grid(5., 100., 1.e4, 256), x*100.)
        with self.assertRaises(ValueError):
            halo_grid(.05, 2., 1., 32)

    def test_grouped_sky(self):
        energy = [10., 20.]
        with tempfile.TemporaryDirectory() as directory:
            f = Path(directory)/"sky.npz"
            np.savez(f, redshift=[0., 2.], energy=energy, background=[[3., 4.], [5., 6.]])
            assert_array_equal(incident(f, energy, 2.), [5., 6.])
            with self.assertRaises(ValueError):
                incident(f, energy, 1.)
            with self.assertRaises(ValueError):
                incident(f, energy[::-1], 0.)

    def test_paired_runs(self):
        halo, net = Halo(1.e11), hydrogen()
        options = dict(cells=24, annuli=6)
        adiabatic, a, meta = build(halo, net, .01, "adiabatic", **options)
        illuminated, b, other = build(halo, net, .01, "self", **options)
        assert_array_equal(a.U, b.U)
        assert_array_equal(a.ions, b.ions)
        self.assertEqual(meta["mdot"], other["mdot"])
        stop = .001*meta["rs"]/halo.v200
        s = adiabatic.advance(a, stop)
        d = snapshot(adiabatic, s, meta)
        self.assertEqual(d["budget_energy"][0], 0.)
        self.assertEqual(d["budget_floor_heat"], 0.)
        self.assertEqual(d["budget_source"][0], 0.)
        self.assertGreater(d["budget_boundary"][0, 0], 0.)
        self.assertLess(d["flow"][0, 0], 0.)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)/"self"
            s = run(illuminated, b, other, out, (0., .001))
            assert_allclose(illuminated.resume(out/"checkpoint.npz").U, s.U)
            with np.load(out/"0.001.npz") as f:
                self.assertGreater(f["budget_energy"][0], 0.)
                self.assertGreater(f["budget_energy"][1], 0.)
                self.assertEqual(f["budget_photons"][0].sum(), 0.)
                self.assertLess(abs(f["residual_energy"])/(a.initial[0]*halo.v200**2), 1.e-12)
            with self.assertRaises(FileExistsError):
                run(illuminated, b, other, out, (0.,))
            with self.assertRaises(ValueError):
                run(illuminated, b, other, out, (0., -1.))

    def test_preilluminated(self):
        halo, net = Halo(1.e11), hydrogen()
        sky = np.ones_like(net.photon)*1.e5
        kwargs = dict(cells=24, annuli=6, background=sky)
        base, a, _ = build(halo, net, .01, "uvb", **kwargs)
        warm, b, _ = build(halo, net, .01, "uvb", initial="sky", **kwargs)
        q, p = base.profile(a), warm.profile(b)
        for key in ("density", "pressure", "velocity"):
            assert_allclose(q[key], p[key], rtol=1.e-12)
        self.assertLess(warm.inputs.reservoir.ions[0], base.inputs.reservoir.ions[0])
        self.assertLess(p["fractions"][-1, 0], q["fractions"][-1, 0])
        self.assertTrue(np.all(p["flux"] <= (1. + 1.e-12)*4*np.pi*sky))
        with self.assertRaises(ValueError):
            build(halo, net, .01, "dark", **kwargs)
        with self.assertRaises(ValueError):
            build(halo, net, .01, "both")


if __name__ == "__main__":
    unittest.main()
