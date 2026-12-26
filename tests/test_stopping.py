"""Exercise survey decisions on complete synthetic bubble histories."""

import json
import unittest

import numpy as np

from rincewind.radial import centers
from study.stopping import CADENCE, DIFFUSIVITIES, assess, decide, schedule


def pair(speed=2., end=6.25, n=16):
    t = np.arange(round(end/CADENCE)+1)*CADENCE
    x = np.r_[.05, np.geomspace(1., 100., n)]
    rho = 1/(4*np.pi*centers(x)**2)
    state = np.stack((rho, -np.ones(n), .1*rho, np.zeros(n)), axis=1)
    wind = dict(t=t, sonic=10., alpha=-2/3, conductivity=0., spitzer=0., saturation=0.,
                diffusivity=DIFFUSIVITIES[0], cfl=.35, vc=1., rsrc=1., inflow=1.,
                thermal_limit=.05, subcycle_enabled=True, inflow_cells=0.,
                speed=speed, energy=1., fp=0., injection=np.array([2/speed**2, 0., 1.]),
                cooling=np.array([[.01, 10.], [.02, 8.]]),
                edges=np.tile(x, (t.size, 1)), q=np.tile(state, (t.size, 1, 1)),
                contact=np.full_like(t, np.nan), shock_radius=np.full_like(t, np.nan),
                ambient_accreted=t.copy(), parcel_edges=np.array([0., 1., 3., 5., 10., 64.]))
    for k in ("parcel_t_shock", "parcel_t_cold", "parcel_t_source", "parcel_t_acc",
              "parcel_t_exit", "parcel_shock_radius", "parcel_shock_chi"):
        wind[k] = np.full(5, np.nan)
    # Bound inflow has a positive total energy flux at the source edge.
    wind["launch_flux"] = t[:, None]*[-1., 0., np.log(100.), 0.]
    wind["inner_flux"] = t[:, None]*[-1., 2., 5., 0.]
    wind["outward"] = t[:, None]*[-1., 3., .2, 0.] - wind["inner_flux"]
    control = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in wind.items()}
    control.update(energy=0., injection=np.zeros(3), speed=8.)
    del control["launch_flux"]
    to_sink = t[:, None]*wind["injection"][0]*[1., 0., 0., 1.]
    wind["inner_flux"] -= to_sink
    wind["outward"] += to_sink
    return wind, control


def both(review):
    return [dict(review, diffusivity=d) for d in DIFFUSIVITIES]


def edge_pair(end=3.):
    """Subsonic inflow sampled on a wider final wind cell than in the control."""
    w, c = pair(end=end)
    for run, face in ((w, 94.), (c, 99.)):
        run["edges"][:, -2] = face
        rho = 1/(4*np.pi*centers(run["edges"][0])**2)
        run["q"][:, :, 0] = rho
        run["q"][:, :, 1] = -.1
        run["q"][:, :, 2] = .1*rho
    w["q"][-5:, -1, 0] *= .985
    return w, c


class Stopping(unittest.TestCase):
    def test_unsupported_physics_on_either_side(self):
        for key, message in (("geometry_kind", "spherical"), ("cold_U", "clouds"),
                             ("turbulence_parameters", "turbulence")):
            for side in (0, 1):
                with self.subTest(key=key, side=side):
                    runs = pair(end=3.)
                    runs[side][key] = 0
                    with self.assertRaisesRegex(ValueError, message):
                        assess(*runs)

    def test_schedule_and_common_age(self):
        self.assertEqual(schedule(2.), (3., 6.25, 12.5, 25.))
        for speed in (4., 8.):
            self.assertEqual(schedule(speed), (3., 6.25, 12.5))
        self.assertEqual(schedule(4., np.nextafter(100., np.inf)), schedule(4.))
        self.assertEqual(schedule(3.)[-2], 8.3375)
        for speed in (0., -2., np.nan):
            with self.assertRaises(ValueError):
                schedule(speed)
        decision = decide(both(assess(*pair(end=3.))))
        self.assertEqual((decision["action"], decision["next_end"]), ("continue", 6.25))
        self.assertEqual(decision["t_w"], 50.)  # Ignore the control's dummy speed.

    def test_quiet_failure_and_settled_fallback(self):
        w, c = pair()
        c["edges"][:, -1] = np.nextafter(100., 0.)
        r = assess(w, c)
        self.assertFalse(r["emerged"])
        self.assertTrue(r["confined"])
        self.assertEqual(r["escape"], 0.)
        w["contact"][200:300], w["shock_radius"][200:300] = 2., 3.
        fallen = assess(w, c)
        self.assertTrue(fallen["emerged"] and fallen["confined"])
        decision = decide([r, dict(fallen, diffusivity=.001)])
        self.assertEqual(decision["action"], "stop")
        self.assertIn("Confinement through", decision["reason"])
        json.dumps(decision, allow_nan=False)

    def test_recent_bursts_hidden_by_net_flux(self):
        w, c = pair()
        # The final 1.0 has zero net wind escape. One outward interval
        # followed by immediate return should veto an early stop.
        w["launch_flux"][-80, 3] = .1*CADENCE*w["injection"][0]
        r = assess(w, c)
        self.assertFalse(r["confined"])
        self.assertAlmostEqual(r["escape"], .1)
        self.assertEqual(decide(both(r))["next_end"], 12.5)

    def test_accumulation_in_source(self):
        w, c = pair(4.)
        w.update(inner_flux=c["inner_flux"], outward=c["outward"])
        r = assess(w, c)
        self.assertEqual(r["storage"], 1.)
        self.assertFalse(r["confined"])
        self.assertIn("unsettled source", r["events"])
        self.assertEqual(decide(both(r))["next_end"], 12.5)
        w["shock_radius"][:] = 1. + w["t"]*.5
        self.assertEqual(decide(both(assess(w, c)))["action"], "stop")

    def test_receding_contact_is_insufficient(self):
        w, c = pair()
        w["contact"][:] = np.maximum(.8, 2.-w["t"])
        w["shock_radius"][:] = 1. + w["t"]*.2
        tested = assess(w, c)
        self.assertFalse(tested["confined"])
        self.assertEqual(decide(both(tested))["next_end"], 12.5)
        w["shock_radius"][:] = np.nan
        w["q"][-40:, 3, 0] *= 2
        unseen = assess(w, c)
        self.assertFalse(unseen["quiet_exterior"])
        self.assertIn("compression without a detected shock", unseen["events"])
        self.assertEqual(decide(both(unseen))["next_end"], 12.5)

    def test_recent_turnaround_and_shell_formation_at_one_resolution(self):
        w, c = pair(4., n=32)
        w["contact"][-81:] = 2. - (w["t"][-81:] - 5.75)**2
        w["shock_radius"][:] = 4.
        w["q"][-32:, 4, 0] *= 10  # Dense gas below the cold threshold.
        needs_time = assess(w, c)
        self.assertEqual(needs_time["events"], ["contact turning or falling back", "cold shell formed or disappeared"])
        reviews = both(assess(*pair(4.))) + both(assess(*pair(4., n=32)))
        self.assertEqual(decide(reviews)["action"], "stop")
        reviews[2] = needs_time
        self.assertEqual(decide(reviews)["next_end"], 12.5)

    def test_shock_stepping_between_mesh_faces(self):
        w, c = pair(8.)
        w["sonic"] = c["sonic"] = .1
        t = w["t"]
        # A single outward step more than doubles the older fitted slope.
        w["shock_radius"] = 3.4 + 1.2*t + .6*(t >= 5.49)
        self.assertFalse(assess(w, c)["events"])
        w["shock_speed"] = np.full_like(t, 1.2)
        self.assertEqual(decide(both(assess(w, c)))["action"], "stop")
        # A real slowdown, stall or retreat should still trigger review.
        mid = 5.75
        later = t > mid
        for speed in (.4, 0., -.4):
            w["shock_radius"][later] = 4. + 1.2*mid + speed*(t[later]-mid)
            w["shock_speed"][later] = speed
            with self.subTest(speed=speed):
                self.assertIn("shock turning or falling back", assess(w, c)["events"])

    def test_sonic_passage_and_extension_limit(self):
        for end, radius in ((6.25, 9.7), (6.25, 10.1), (12.5, 10.1)):
            with self.subTest(end=end, radius=radius):
                w, c = pair(8., end)
                w["shock_radius"][:] = radius + .5*(w["t"]-end)
                r = assess(w, c)
                self.assertIn("shock sonic passage", r["events"])
                decision = decide(both(r))
                self.assertEqual(decision["unresolved_at_cap"], end == 12.5)
                if end == 6.25:
                    self.assertEqual(decision["next_end"], 12.5)
                else:
                    self.assertEqual(decision["action"], "stop")
                    self.assertIn("unresolved", decision["reason"])
                    r["guards"].append("parcel label range nearly exhausted")
                    held = decide(both(r))
                    self.assertEqual(held["action"], "hold")
                    self.assertTrue(held["unresolved_at_cap"])

    def test_young_cohort_without_perpetual_extensions(self):
        w, c = pair(8.)
        w["shock_radius"][:] = 1. + .5*w["t"]
        w["parcel_t_shock"][:4] = [5.51, 6., 6., 6.]
        w["parcel_shock_chi"][:4] = 1.
        w["parcel_t_source"][2] = 6.2
        w["parcel_t_cold"][3] = 2.
        r = assess(w, c)
        self.assertEqual((r["eligible_mass"], r["young_labels"], r["young_mass"]), (0., 2, 3.))
        self.assertEqual(decide(both(r))["next_end"], 12.5)
        # The first label reaches 0.75 at exactly this output. Continuing
        # passages may now be censored individually during steady expansion.
        w["parcel_t_shock"][0] = 5.5
        r = assess(w, c)
        self.assertEqual((r["eligible_mass"], r["young_labels"], r["young_mass"]), (1., 1, 2.))
        self.assertEqual(decide(both(r))["action"], "stop")

    def test_boundary_guard_reconstructs_flux_and_checks_full_history(self):
        w, c = pair(end=3.)
        w["inner_flux"] += .1*w["t"][:, None]
        w["outward"] -= .1*w["t"][:, None]
        clean = assess(w, c)
        self.assertFalse(clean["guards"])
        w["outward"][12, 2] += .1*CADENCE
        w["q"][15, -1, 2] *= 1.1  # No detected shock at the outer edge.
        danger = assess(w, c)
        self.assertEqual(danger["guards"], ["outer boundary margin", "outer flux differs from control"])
        self.assertEqual(decide([danger, both(clean)[1]])["action"], "hold")

    def test_isolated_edge_deficit_is_reported_separately(self):
        r = assess(*edge_pair(end=6.25))
        self.assertEqual(r["edge_density_advisory_frames"], 5)
        self.assertAlmostEqual(r["edge_density_advisory_peak"], .015)
        self.assertEqual(r["leading_radius"], 1.)
        self.assertTrue(r["quiet_exterior"] and r["confined"])
        self.assertFalse(r["guards"])
        self.assertEqual(decide(both(r))["action"], "stop")

    def test_edge_exception_is_limited_to_ambient_inflow(self):
        for feature in ("compression", "large deficit", "pressure", "velocity",
                        "tracer", "neighbor", "outflow", "supersonic", "matched grid",
                        "outside control range"):
            w, c = edge_pair()
            q = w["q"][-1]
            if feature == "compression":
                q[-1, 0] *= 1.03
            elif feature == "large deficit":
                q[-1, 0] *= .99
            elif feature == "pressure":
                q[-1, 2] *= 1.015
            elif feature == "velocity":
                q[-1, 1] += .015
            elif feature == "tracer":
                q[-1, 3] = .001
            elif feature == "neighbor":
                q[-2, 0] *= .985
            elif feature in ("outflow", "supersonic"):
                q[:, 1] = c["q"][-1, :, 1] = .1 if feature == "outflow" else -1.
            elif feature == "matched grid":
                w["edges"][-1] = c["edges"][-1]
                q[:] = c["q"][-1]
                q[-1, 0] *= .985
            else:
                # Even in a wider cell, reject a deficit that also exceeds
                # 1% relative to the outermost control sample.
                for run in (w, c):
                    run["q"][-1, -2:, 0] = c["q"][-1, -1, 0]
                q[-1, 0] *= .985
            with self.subTest(feature=feature):
                self.assertIn("outer boundary margin", assess(w, c)["guards"])

    def test_edge_advisory_cannot_mask_independent_holds(self):
        for feature in ("parcel", "flux", "shock", "contact", "interior"):
            w, c = edge_pair()
            if feature == "parcel":
                w["parcel_t_exit"][0] = 2.9
            elif feature == "flux":
                w["outward"][-1, 2] += .02*CADENCE
            elif feature == "interior":
                w["q"][10, -2, 0] *= 1.02
            else:
                w["contact" if feature == "contact" else "shock_radius"][-1] = 80.
            with self.subTest(feature=feature):
                r = assess(w, c)
                self.assertEqual(r["edge_density_advisory_frames"], 5)
                self.assertEqual(decide(both(r))["action"], "hold")

    def test_label_guard_includes_missed_passages_and_control_sink(self):
        for change in ("passage", "compression", "sink"):
            with self.subTest(change=change):
                w, c = pair()
                if change == "passage":
                    w["parcel_t_shock"][-1] = .1
                elif change == "compression":
                    w["q"][300, 4, 0] *= 100.
                else:
                    c["ambient_accreted"][-1] = 61.
                review = assess(w, c)
                self.assertGreaterEqual(review["label_fraction"], .95)
                self.assertEqual(decide(both(review))["action"], "hold")

    def test_reject_partial_or_mixed_reviews(self):
        w, c = pair()
        a, b = both(assess(w, c))
        for reviews in ([], [a], [a, a], [a, b, dict(a, n=32)], [a, dict(b, end=3.)],
                        [a, dict(b, model=dict(b["model"], labels="other"))]):
            with self.assertRaises(ValueError):
                decide(reviews)
        for key, value in (("diffusivity", .001), ("parcel_edges", c["parcel_edges"]*2),
                           ("t", c["t"]+.1), ("parcel_t_source", np.full(5, 7.)),
                           ("inner_flux", np.full_like(c["inner_flux"], np.nan))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                assess(w, dict(c, **{key: value}))


if __name__ == "__main__":
    unittest.main()
