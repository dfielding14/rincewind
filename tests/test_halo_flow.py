"""Matched halo switches, initial pressure, conservation and disk output."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind.radhydro import hydrogen, rays
from study.halo_flow import build, core_annuli, halo_grid, incident, run, snapshot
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

    def test_opaque_core(self):
        # At infinite optical depth, a core intercepts its projected area.
        # An annulus spanning the limb would overestimate that area.
        edge = np.array([1., 1.2, 1.4, 1.7, 2., 4., 10.])
        for grade in (1, 3):
            sky = core_annuli(edge, 2.5, 6, grade)
            self.assertEqual(len(sky)-1, 8*grade+6)
            paths = rays.chords(edge, sky)
            for shell in range(1, 5):
                tau = 1.e5*paths.length[:shell].sum(0)
                area = paths.area @ -np.expm1(-2*tau)
                assert_allclose(area, np.pi*edge[shell]**2, rtol=2.e-14)
        for radius, count in ((.5, 10), (10., 10), (2., 0), (2., 1.5)):
            with self.assertRaises(ValueError):
                core_annuli(edge, radius, count)

    def test_resolve_cold_gas_in_angle(self):
        h, atom = Halo(1.e11), hydrogen()
        base, a, p = build(h, atom, .01, "self", cells=24, annuli=8)
        model, b, q = build(h, atom, .01, "self", cells=24, annuli=8,
                            align_rays=.35, rays_per_shell=2)
        assert_array_equal(p["edge"], q["edge"])
        assert_array_equal(a.U, b.U)
        assert_array_equal(a.ions, b.ions)
        self.assertTrue(np.isin(q["edge"][q["edge"] <= .35*q["rs"]], q["annuli"]).all())
        end = model.advance(b, .001*q["rs"]/h.v200)
        other = snapshot(model, end, q)
        sent = other["budget_photons"][:2].sum(axis=0)
        assert_allclose(other["residual_photons"]/np.maximum(1., sent), 0., atol=1.e-12)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"check.npz"
            model.save(end, path)
            assert_array_equal(model.resume(path).U, end.U)
            with self.assertRaises(ValueError):
                base.resume(path)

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

    def test_same_circular_speed_with_rescaled_background(self):
        """Optical depths and ion histories are unchanged at equal r/R and tV/R."""
        halo = Halo(1.e11)
        scale = halo.hubble / Halo(halo.mass_msun, 2.).hubble
        twin = Halo(halo.mass_msun * scale, 2.)
        net = hydrogen()
        sky = np.full_like(net.photon, 3.e4)

        def evolve(h, background):
            w, x, meta = build(h, net, .01, "both", cells=24, annuli=6,
                               background=background)
            x = w.advance(x, .05 * meta["rs"] / h.v200)
            return snapshot(w, x, meta)

        a, b = evolve(halo, sky), evolve(twin, sky / scale)
        for key, power in dict(edge=1, time=1, mdot=1, density=-1, flux=-1,
                               velocity=0, temperature=0, fractions=0,
                               budget_photons=2).items():
            with self.subTest(key=key):
                assert_allclose(b[key] / scale**power, a[key], rtol=2.e-8)
        self.assertGreater(a["budget_energy"][1], 0.)  # absorbed light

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
