"""Small synthetic archive tests. Run python -m unittest tests.test_analyze."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from rincewind.diagnostics import cooling_masks, hot_inflow
from rincewind.turbulence import Turbulence

from study.analyze import analyze, clean, jump_check, read_case
from study.benchmark import same_case
from study.parcel_peaks import measure as parcel_peaks


def archive(n, wind):
    t = np.array([0., 1., 2.])
    missing = np.full(5, np.nan)
    q = np.ones((len(t), n, 4))
    q[:, :, 3] = 0.
    fields = dict(t=t, sonic=1., energy=30. if wind else 0., speed=8., alpha=0., fp=0.,
                  cfl=.35, vc=1., rsrc=1., inflow=2., cooling=[[.01, 1.], [.02, 1.]],
                  conductivity=0., diffusivity=.001, spitzer=0., saturation=0.,
                  fixed=not wind, field_cells=n/256 if wind else 0., inflow_cells=n/256,
                  cooling_cells=n/32, inflow_cut=np.nan, q=q, U=q, steps=t, substeps=t, retries=t,
                  injection=[1., 0., 60.] if wind else np.zeros(3), source=np.zeros(4),
                  edges=np.tile(np.geomspace(.05, 100., n+1), (len(t), 1)),
                  residual=np.zeros((3, 4)), outward=np.zeros((3, 4)), force=np.zeros(3),
                  radiated=t*(3. if wind else 2.), seconds=.1, thermal_peak=[.01, .01],
                  contact=[np.nan, 2., 3.] if wind else np.full(3, np.nan),
                  parcel_edges=2*np.arange(6.), parcel_t_entry=np.zeros(5),
                  parcel_t_shock=[.25, .5, 1.8, .5, np.nan] if wind else missing,
                  parcel_t_cold=[.8, .4, 1.8, np.nan, np.nan] if wind else [np.nan, 0., 1., 1., np.nan],
                  parcel_t_post=[.8, 1.1, 1.8, np.nan, np.nan] if wind else missing,
                  parcel_t_acc=missing if wind else [1., 1.5, np.nan, np.nan, np.nan],
                  parcel_t_source=missing, parcel_t_exit=missing, parcel_r=np.full((3, 5), 2.),
                  parcel_shock_chi=[1., np.nan, 1., 1., np.nan] if wind else missing)
    return fields


class Analysis(unittest.TestCase):
    def test_hot_inflow_requires_passage(self):
        shock = np.array([np.nan, np.nan, .5, .5, .5, .5])
        cold = np.array([np.nan, 0., np.nan, .5, .5-.003, .49])
        hot = hot_inflow(dict(parcel_t_shock=shock, parcel_t_cold=cold))
        np.testing.assert_array_equal(np.flatnonzero(hot), [2, 3, 4])

    def test_parcel_peaks(self):
        # Only the first two parcels started cold, were shocked and stayed outside.
        run = archive(8, True)
        run.update(gamma=1.5, ambient_accreted=[0., 3.], parcel_edges=np.array([0., 2., 8., 9., 10., 11.]),
                   parcel_t_cold=np.array([0., 0., 1., 0., 0.]), parcel_t_shock=np.array(run["parcel_t_shock"]),
                   parcel_r_max=np.array([3., 5., 7., 8., 9.]), parcel_T_max=np.array([.25, .75, 9., 9., 9.]))
        run["parcel_t_source"][3] = 1.
        np.testing.assert_allclose(parcel_peaks(run), [1.5, 4., 3., 2.5, 1.25])

    def test_cooling_age_boundaries(self):
        # At t = 1 all parcels but the last have just reached the observation age.
        # The third cools in the step of its shock. The sixth had already cooled in the inflow.
        run = dict(t=np.array([0., 1.]), parcel_t_shock=np.array([.25]*6 + [.26]), parcel_shock_chi=np.ones(7),
                   parcel_t_cold=np.array([1., np.nan, .25, .7, .7, .24, .7]),
                   parcel_t_source=np.array([np.nan]*3 + [1.] + [np.nan]*3),
                   parcel_t_exit=np.array([np.nan]*4 + [1.] + [np.nan]*2))
        eligible, cooled = cooling_masks(run)
        np.testing.assert_array_equal(np.flatnonzero(eligible), [0, 1, 2])
        np.testing.assert_array_equal(np.flatnonzero(cooled), [0, 2])

    def test_jump_check(self):
        t = np.linspace(0., 2., 19)
        radius = 2+3*t
        radius[9] = np.nan
        stats = jump_check(t, radius, np.full_like(t, 3.2))
        self.assertEqual(stats["speed_samples"], 2)
        self.assertAlmostEqual(stats["speed_abs_error_p50"], .2)

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        measure = patch("study.resolution.measure", return_value={})
        self.measure = measure.start()
        self.addCleanup(measure.stop)

    def test_thin_shell_warning(self):
        path = self.root/"wind.npz"
        wind = archive(256, True)
        del wind["parcel_edges"]  # Shell resolution is available without parcel tracking.
        np.savez(path, **wind)
        for width, warn in ((None, False), (1., True), (2., True), (3.5, True), (4., False), (11., False)):
            with self.subTest(width=width):
                self.measure.return_value = {"shell_cells_p50": width}
                flags = read_case(path)["stats"]["flags"]
                self.assertEqual("median cold shell width below 4 cells" in flags, warn)
        # A broad shell late in the run can hide a thin shell during formation.
        for lower, warn in ((2., True), (4., False)):
            self.measure.return_value = {"shell_cells_p50": 26., "shell_cells_p10": lower}
            flags = read_case(path)["stats"]["flags"]
            self.assertEqual("cold shell width below 4 cells at the 10th percentile" in flags, warn)

    def test_wide_shell_can_have_an_unresolved_inner_edge(self):
        path = self.root/"wind.npz"
        wind = archive(256, True)
        for target, measured, warn in ((4, .15, True), (4, 1., False), (4, None, False), (0, .15, False)):
            wind["field_cells"] = target
            np.savez(path, **wind)
            self.measure.return_value = {"shell_cells_p10": 100., "field_cells_p10": measured}
            flags = read_case(path)["stats"]["flags"]
            self.assertEqual("inner Field length below 1 cell at the 10th percentile" in flags, warn)

    def test_upstream_cooling_layer(self):
        path = self.root/"wind.npz"
        wind = archive(256, True)
        # Only the initial profile is cold inside r=3. The last output is at stall.
        wind["q"][0, wind["edges"][0, 1:] < 3., :3] = [2., -1., .02]
        wind.update(sonic=10., shock_radius=[np.nan, 2., 2.], shock_speed=[np.nan, 2., 0.],
                    shock_T_pre=[np.nan, .04, .04], shock_mach=[np.nan, 12., 4.],
                    parcel_shock_radius=[2., 2., 4., 2., np.nan],
                    parcel_shock_speed=[2., 2., 2., -1., np.nan],
                    parcel_shock_T_pre=[.04, .04, 1., .04, np.nan])
        np.savez(path, **wind)
        row = read_case(path)["stats"]
        check = row["upstream"]
        self.assertEqual(check["checked_frames"], 1)
        frame, = check["mismatches"]
        self.assertEqual((frame["t"], frame["mach"]), (1., 12.))
        self.assertAlmostEqual(frame["mach_from_initial"], 3/np.sqrt(5/3*.01))
        self.assertEqual((check["checked_mass"], check["mismatch_mass"], check["eligible_mismatch_mass"]),
                         (3., 2., 1.))
        self.assertEqual((row["first"], row["recooled"], row["fraction_075"]), (2., 1., .5))
        # The two crossings still count when the mismatch occurs between saved outputs.
        wind["shock_T_pre"][1] = .01
        np.savez(path, **wind)
        row = read_case(path)["stats"]
        self.assertEqual(row["upstream"]["mismatches"], [])
        self.assertIn("hot upstream sample over initially cold inflow", row["flags"])
        # Shrink the discrepant label to just under 2% of the cooling sample.
        np.savez(path, **dict(wind, parcel_edges=np.r_[0., 2*np.arange(5.)+.04]))
        row = read_case(path)["stats"]
        self.assertAlmostEqual(row["upstream"]["eligible_mismatch_mass"]/row["eligible"], .02/1.02)
        self.assertNotIn("hot upstream sample over initially cold inflow", row["flags"])
        np.savez(path, **dict(wind, sonic=1.))
        self.assertNotIn("upstream", read_case(path)["stats"])

    def test_matched_and_refined(self):
        for n in (256, 512):
            for wind in (False, True):
                run = archive(n, wind)
                if wind and n == 256:
                    run.update(contact=[np.nan, 2.2, 3.3], radiated=np.array([0., 3., 7.]))
                np.savez(self.root/f"{n}-{wind}.npz", **run)
        report = clean(analyze(self.root))
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["skipped"], {})
        w = next(s for s in report["runs"] if s["energy"] and s["n"] == 256)
        self.assertEqual((w["first"], w["recooled"], w["swept"]), (2., 1., 4.))
        self.assertEqual((w["eligible"], w["fraction_075"]), (2., .5))
        p = w["pair"]
        self.assertEqual((p["delayed"], p["wind_only"], p["control_only"]), (2., 1., 1.))
        self.assertAlmostEqual(p["excess_over_injected"], 3./120)
        self.assertEqual(len(report["differences"]), 2)
        d = next(d for d in report["differences"] if "first" in d)
        self.assertAlmostEqual(d["contact_p95"], .1)
        self.assertIsNone(d["shock_p95"])
        self.assertAlmostEqual(d["excess_over_injected"], 1./120)
        self.assertEqual(d["common_fraction_075"], 0.)

    def test_cross_device_roundoff(self):
        path = self.root/"case.npz"
        data = archive(256, True)
        np.savez(path, **data)
        reference = read_case(path)
        data["inflow"] *= 1. + 2.e-15
        data["parcel_edges"] *= 1. + 2.e-15
        np.savez(path, **data)
        self.assertTrue(same_case(reference, read_case(path)))
        for key, value in (("inflow", 2.001), ("parcel_edges", np.arange(6.)), ("precursor_cells", 4),
                           ("alpha", 1.e-16), ("t", np.array([0., 1., 2.1]))):
            np.savez(path, **dict(data, **{key: value}))
            self.assertFalse(same_case(reference, read_case(path)), key)

    def test_match_turbulence_and_scale_only_active_mesh_targets(self):
        def save(name, n, shell, model, *, wind=True, fit=False):
            run = dict(archive(n, wind), field_cells=0., cooling_cells=16., shell_cells=shell, outer_contact=fit,
                       diffusivity=0., subcycle_enabled=False)
            if model is not None:
                values = model.parameters()
                run.update(turbulence_names=model._fields[:len(values)], turbulence_parameters=values)
            np.savez(self.root/name, **run)

        local = Turbulence()
        filtered = Turbulence(rt_scale=.003)
        save("coarse", 256, 12, local)
        save("control", 256, 0, local, wind=False)
        save("no_mixing", 256, 0, None, wind=False)
        save("other_control", 256, 0, filtered, wind=False)
        save("fine", 512, 24, local)
        save("other_mesh", 512, 12, local)
        save("other_contact", 512, 24, local, fit=True)
        save("other_model", 512, 24, filtered)
        report = clean(analyze(self.root))
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["skipped"], {})
        rows = {s["file"]: s for s in report["runs"]}
        self.assertEqual(rows["coarse.npz"]["pair"]["control"], "control.npz")
        self.assertEqual(rows["other_model.npz"]["turbulence_rt_scale"], .003)
        change, = report["differences"]
        self.assertEqual((change["coarse"], change["fine"]), ("coarse.npz", "fine.npz"))

    def test_skip_unrecognized_turbulence(self):
        run = archive(16, True)
        model = Turbulence()
        np.savez(self.root/"missing", **run, turbulent_mach2=np.zeros((3, 16)))
        np.savez(self.root/"reordered", **run, turbulence_parameters=model,
                 turbulence_names=model._fields[::-1])
        report = analyze(self.root)
        self.assertFalse(report["runs"])
        for name in ("missing.npz", "reordered.npz"):
            self.assertIn("turbulence coefficient", report["skipped"][name])

    def test_incomplete_or_mismatched(self):
        np.savez(self.root/"wind.npz", **archive(256, True))
        np.savez(self.root/"control.npz", **dict(archive(256, False), parcel_edges=np.arange(6.)))
        (self.root/"incomplete.npz").write_bytes(b"unfinished")
        report = analyze(self.root)
        self.assertIn("incomplete.npz", report["skipped"])
        wind = next(s for s in report["runs"] if s["energy"])
        self.assertNotIn("pair", wind)
        self.assertIn("missing control", wind["flags"])
        self.assertFalse(report["differences"])

    def test_entries_and_coverage(self):
        control = archive(256, False)
        control["parcel_t_entry"][0] = .1
        wind = archive(256, True)
        wind["parcel_t_shock"] = [.25, .5, np.nan, .5, 1.5]
        np.savez(self.root/"w.npz", **wind)
        np.savez(self.root/"c.npz", **control)
        row = next(s for s in analyze(self.root)["runs"] if s["energy"])
        self.assertEqual(row["pair"]["unmatched"], 1.)
        self.assertEqual(row["pair"]["wind_only"], 0.)
        self.assertEqual(row["missed_labels_inside_sweep"], 1)
        self.assertIn("last parcel swept", row["flags"])

    def test_launch_and_temporal_controls(self):
        wind = archive(256, True)
        t = wind["t"][:, None]
        losses = np.zeros((3, 256))
        losses[:, :1] = 3*t
        wind.update(launch_flux=t*[.75, 0., 39., .75], inner_flux=t*[-.25, 0., -4., -.25],
                    source=[1., 0., 46., 1.], shell_radiated=losses, thermal_limit=.025,
                    subcycle_enabled=False)
        np.savez(self.root/"wind.npz", **wind)
        np.savez(self.root/"control.npz", **archive(256, False))
        row = next(s for s in analyze(self.root)["runs"] if s["energy"])
        self.assertEqual(row["source_energy_residual"], 0.)
        self.assertAlmostEqual(row["launch_energy_over_injected"], .65)
        self.assertAlmostEqual(row["accreted_wind_over_injected"], .25)
        self.assertIn("missing control", row["flags"])
