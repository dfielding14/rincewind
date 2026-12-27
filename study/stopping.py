"""Review completed bubble archives on the survey's fixed output grid.

Assess one wind and its same-age control at a time. Only the small review
records need to stay in memory for the joint decision. All thresholds are
survey heuristics in units R_star = v_circ = 1.
"""

from hashlib import sha256
from math import ceil

import numpy as np

from rincewind.diagnostics import POSTSHOCK_AGE, cooling_masks, hot_inflow
from rincewind.mesh import shell_bounds
from rincewind.physics import GAMMA
from rincewind.radial import centers, volumes

CADENCE = .0125
FIRST = 3.
COMMON = 6.25
WINDOW = 1.
DIFFUSIVITIES = (1.e-4, 1.e-3)
MARGIN = .8
PROFILE_TOL = .01


def schedule(speed, rout=100.):
    """Comparison ages, nominal horizon and one optional doubling, without duplicates."""
    if not (0 < speed < np.inf and 1 < rout < np.inf):
        raise ValueError("Require positive wind speed and an outer edge beyond the source")
    # A mesh boundary can differ from its input by a few ulps.
    frames = ceil(round(max(COMMON, rout/(4*speed))/CADENCE, 10))
    target = round(frames*CADENCE, 4)
    return tuple(sorted({FIRST, COMMON, target, 2*target}))


# Read each large array only once from an NPZ. In particular, parcel paths and
# shell integrals U are unnecessary. q and the mesh determine ambient mass.
MODEL = "sonic alpha conductivity spitzer saturation cfl vc rsrc inflow thermal_limit subcycle_enabled".split()
TIMES = "parcel_t_acc parcel_t_source parcel_t_exit parcel_t_shock parcel_t_cold".split()


def _read(run, powered, cadence):
    if "geometry_kind" in run:
        raise ValueError("The stopping survey assumes a spherical flow")
    if "cold_U" in run or "cold_classes" in run:
        raise ValueError("The stopping survey requires parcel tracking in a single gas without clouds")
    if any(k.startswith(("turbulence_", "turbulent_")) for k in run):
        raise ValueError("The stopping survey requires prescribed diffusivities and excludes evolved turbulence")
    keys = MODEL + TIMES + ("diffusivity cooling t injection energy inflow_cells parcel_edges "
                            "outward inner_flux ambient_accreted edges q").split()
    if powered:
        keys += "speed fp contact shock_radius parcel_shock_radius launch_flux parcel_shock_chi".split()
    a = {k: np.asarray(run[k]) for k in keys}
    t, labels, x = a["t"], a["parcel_edges"], a["edges"]
    if (t.ndim != 1 or t.size < 2 or
            not np.allclose(t, np.arange(t.size)*cadence, atol=1.e-11, rtol=0)):
        raise ValueError("Need the full history at the original output cadence")
    if (labels.ndim != 1 or labels.size < 2 or labels[0] != 0 or not np.all(np.diff(labels) > 0)
            or not np.isfinite(labels).all()):
        raise ValueError("Need increasing parcel mass edges starting at zero")
    if (x.ndim != 2 or x.shape[0] != t.size or not np.all(x[:, [0, -1]] == x[0, [0, -1]])
            or a["q"].shape != (t.size, x.shape[1]-1, 4)):
        raise ValueError("Incomplete mesh or gas history")
    for k in TIMES:
        if a[k].shape != (labels.size-1,) or np.any((a[k] < 0) | (a[k] > t[-1])):
            raise ValueError(f"{k} needs a complete archive from this review age")
    for k in ("outward", "inner_flux", "ambient_accreted") + (("launch_flux",) if powered else ()):
        shape = t.shape if k == "ambient_accreted" else (t.size, 4)
        if a[k].shape != shape or not np.isfinite(a[k]).all():
            raise ValueError(f"Invalid or incomplete {k}")
    if powered:
        if "shock_speed" in run:
            a["shock_speed"] = np.asarray(run["shock_speed"])
            if a["shock_speed"].shape != t.shape or np.isinf(a["shock_speed"]).any():
                raise ValueError("Invalid shock_speed")
        for k in ("contact", "shock_radius", "parcel_shock_radius", "parcel_shock_chi"):
            shape = (labels.size-1,) if k.startswith("parcel_") else t.shape
            if a[k].shape != shape or np.isinf(a[k]).any():
                raise ValueError(f"Invalid {k}")
    return a


def _mass_at(x, q, radius):
    """Ambient mass inside this radius, with the tracker's volume interpolation."""
    mass = volumes(x)*q[:, 0]*np.maximum(1-q[:, 3], 0.)
    return np.interp(radius**3, x**3, np.r_[0., np.cumsum(mass)])


def _profiles(w, c):
    """Check for disturbances independently of persistent shock detections."""
    t = w["t"]
    proxy, shell = np.zeros(t.size), np.zeros(t.size, bool)
    leading = np.fmax.reduce(w["parcel_shock_radius"], initial=1.)
    edge_frames, edge_peak = 0, 0.
    used = 0.
    for run in (w, c):
        touched = (np.isfinite(run["parcel_t_shock"]) | np.isfinite(run["parcel_t_source"])
                   | np.isfinite(run["parcel_t_acc"]))
        used = max(used, run["parcel_edges"][1:][touched].max(initial=0.))
    quiet = True
    for i, (x, q, y, ref) in enumerate(zip(w["edges"], w["q"], c["edges"], c["q"])):
        for edges, state in ((x, q), (y, ref)):
            if (not np.all(np.diff(edges) > 0) or not np.isfinite(state).all()
                    or not np.all(state[:, ::2] > 0)):
                raise ValueError("Invalid mesh or gas state")
        # The wind and control meshes differ. Interpolate density and
        # pressure as power laws to avoid spurious differences in the halo.
        r, s = np.log(centers(x)), np.log(centers(y))
        rho, p = (np.exp(np.interp(r, s, np.log(col))) for col in ref[:, ::2].T)
        v = np.interp(r, s, ref[:, 1])
        deficit = 1.-q[:, 0]/rho
        acoustic = np.maximum(abs(q[:, 2]/p-1), abs(q[:, 1]-v)/np.maximum(1., abs(v)))
        disturbed = ((x[:-1] >= 1.) &
                     ((abs(deficit) > PROFILE_TOL) | (acoustic > PROFILE_TOL) | (q[:, 3] > PROFILE_TOL)))
        # The last cell has a one-sided reconstruction. With subsonic
        # inflow it can lose density relative to the balanced control even
        # with no outgoing wave. Require agreement with the outermost
        # control sample inside this wider cell and bound the discrepancy
        # at the centroid. No other cell or front gets this allowance.
        if (PROFILE_TOL < deficit[-1] <= 2*PROFILE_TOL
                and MARGIN*x[-1] <= x[-2] < y[-2]
                and q[-1, 0] >= (1.-PROFILE_TOL)*ref[-1, 0]
                and -np.sqrt(GAMMA*q[-1, 2]/q[-1, 0]) < q[-1, 1] < 0. and v[-1] < 0.
                and acoustic[-1] <= PROFILE_TOL and q[-1, 3] <= 1.e-10 and not disturbed[-2]):
            disturbed[-1] = False
            edge_frames += 1
            edge_peak = max(edge_peak, float(deficit[-1]))
        if t[i] >= t[-1]-WINDOW and disturbed.any():
            quiet = False
        _, a, b, j = shell_bounds(q, rho, w["cooling"][0, 0], np.searchsorted(x, 1.), xp=np)
        proxy[i], shell[i] = x[j] if j else 0., b > a
        front = np.fmax.reduce([1., w["contact"][i], w["shock_radius"][i], proxy[i]])
        leading = max(leading, front, x[1:][disturbed].max(initial=0.))
        used = max(used, w["ambient_accreted"][i] + _mass_at(x, q, front),
                   c["ambient_accreted"][i] + _mass_at(y, ref, 1.))
    return proxy, shell, quiet, float(leading), float(used/w["parcel_edges"][-1]), edge_frames, edge_peak


def _motion(t, radius, sonic, name, events, speed=None):
    """Check the last code time for appearance, reversal and sonic passage."""
    visible = radius > 1.
    if not visible.any():
        return
    if not visible.all():
        events.append(f"{name} appeared or disappeared")
        return
    # Fit two half-windows. Require a speed change large compared with
    # percent-level radius jitter before calling a slowdown a turnaround.
    mid = len(t)//2
    old, new = (np.polyfit(t[k]-t[-1], radius[k], 1)[0]
                for k in (slice(None, mid+1), slice(mid, None)))
    tol = .01*np.median(radius)/WINDOW
    slowing = old > tol and new < .5*old
    if slowing and name == "shock":
        # A shock that moves onto the next mesh face can inflate the first
        # fitted slope. Require the jump speeds to confirm the slowdown.
        # With only positions, require a near stall. Reversals stand alone.
        if speed is not None and np.isfinite(speed).all():
            slowing = np.median(speed[mid:]) <= max(tol, .5*np.median(speed[:mid+1]))
        else:
            slowing = new <= tol
    if new < -tol or slowing or (old < -tol and new > tol):
        events.append(f"{name} turning or falling back")
    crossed = radius.min() < sonic <= radius.max()
    approaching = abs(new) > tol and 0 < (sonic-radius[-1])/new <= WINDOW
    if sonic > 1. and (crossed or approaching):
        events.append(f"{name} sonic passage")


def assess(wind, control, *, cadence=CADENCE):
    """Summarize a wind and control at one review age. Older archives can specify cadence."""
    if not 0 < cadence <= WINDOW/8:
        raise ValueError("Need at least eight intervals per review window")
    w, c = _read(wind, True, cadence), _read(control, False, cadence)
    for k in MODEL + ["t", "cooling", "diffusivity", "inflow_cells", "parcel_edges"]:
        if not np.array_equal(w[k], c[k]):
            raise ValueError(f"Wind and control differ in {k}")
    x, y = w["edges"], c["edges"]
    if x.shape != y.shape or not np.allclose(x[0, [0, -1]], y[0, [0, -1]], atol=0, rtol=1.e-12):
        raise ValueError("Match wind and control resolution and boundary radii")
    t, m0, rout = w["t"], float(w["inflow"]), float(x[0, -1])
    speed, end = float(w["speed"]), float(t[-1])
    mdot, _, power = w["injection"]
    if (w["vc"] != 1 or w["rsrc"] != 1 or not 0 < m0 < np.inf
            or not (mdot > 0 and power > 0 and w["energy"] > 0)
            or np.any(c["injection"]) or c["energy"] != 0
            or not np.isclose(speed, np.sqrt(2*power/mdot))):
        raise ValueError("Use a powered bubble and a wind-off control in survey units")
    if end not in schedule(speed, rout):
        raise ValueError(f"t={end} is not a scheduled review age")

    recent = t >= end-WINDOW
    proxy, shell, quiet, leading, used, edge_frames, edge_peak = _profiles(w, c)
    # outward is the net loss through both boundaries. The recorded inner
    # flux points to increasing radius, so add it back before differencing.
    f, g = (np.diff(run["outward"]+run["inner_flux"], axis=0)/cadence for run in (w, c))
    boundary = float(np.max(abs(f-g)/np.maximum(abs(g), m0)))
    guards, events = [], []
    if leading >= MARGIN*rout or any(np.isfinite(a["parcel_t_exit"]).any() for a in (w, c)):
        guards.append("outer boundary margin")
    if boundary > .01:
        guards.append("outer flux differs from control")
    if used >= .95:
        guards.append("parcel label range nearly exhausted")

    contact, shock = w["contact"][recent], w["shock_radius"][recent]
    jump = w["shock_speed"][recent] if "shock_speed" in w else None
    _motion(t[recent], contact, float(w["sonic"]), "contact", events)
    _motion(t[recent], shock, float(w["sonic"]), "shock", events, jump)
    if np.any(shell[recent] != shell[-1]):
        events.append("cold shell formed or disappeared")
    if np.any((proxy[recent] > 1.) & ~np.isfinite(shock)):
        events.append("compression without a detected shock")

    eligible, _ = cooling_masks(w)
    hit = w["parcel_t_shock"]
    maturity = hit + POSTSHOCK_AGE
    young = (hot_inflow(w) & np.isfinite(w["parcel_shock_chi"]) & (maturity > end)
             & ~(w["parcel_t_source"] <= maturity) & ~(w["parcel_t_exit"] <= maturity))
    # New labels continue to arrive during steady expansion. Censor them
    # once the recent cohort has mature representatives. Allow a new or
    # ending episode time to mature when those representatives are absent.
    sampled = np.any(eligible & (maturity >= end-WINDOW))
    if young.any() and (not sampled or not np.isfinite(shock[-1])):
        events.append("young postshock cohort")

    flux = np.diff(w["launch_flux"][recent], axis=0)/cadence
    # Remove the advected gravitational energy at R_star, including the
    # positive energy flux of infalling, gravitationally bound gas.
    mass, tracer = flux[:, 0], flux[:, 3]
    energy = flux[:, 2] - (np.log(1/rout)-1)*mass
    escape = float(max(np.max(abs(tracer))/mdot, mass.max()/mdot, energy.max()/power))
    # Wind trapped but still accumulating inside the source can launch later.
    inner = np.diff(w["inner_flux"][recent, 3])/cadence
    storage = float(np.max(abs(mdot + inner - tracer))/mdot)
    settled = (np.ptp(mass) <= .05*max(m0, mdot) and np.ptp(energy) <= .05*max(m0, power)
               and storage <= .05 and np.ptp(np.nan_to_num(contact)) <= .01)
    confined = (settled and escape <= .01 and quiet and not np.any(contact > 1.)
                and not np.isfinite(shock).any() and not np.any(hit >= end-WINDOW) and not events)
    if not confined and not np.any(contact > 1.) and not np.isfinite(shock).any() and not settled:
        events.append("unsettled source")

    dm = np.diff(w["parcel_edges"])/m0
    model = {k: w[k].item() for k in MODEL + ["energy", "fp", "speed"]}
    model.update(rin=round(float(x[0, 0]), 12), rout=round(rout, 12),
                 labels=sha256(w["parcel_edges"].tobytes()).hexdigest(),
                 cooling=w["cooling"].tolist())
    return dict(model=model, n=x.shape[1]-1, diffusivity=float(w["diffusivity"]), end=end,
                cadence=cadence, guards=guards, events=events, confined=bool(confined),
                emerged=bool(np.any(w["contact"] > 1.)), escape=escape, storage=storage, settled=bool(settled),
                quiet_exterior=bool(quiet), leading_radius=leading, boundary_difference=boundary,
                edge_density_advisory_frames=edge_frames, edge_density_advisory_peak=edge_peak,
                label_fraction=used, eligible_labels=int(eligible.sum()), eligible_mass=float(dm[eligible].sum()),
                young_labels=int(young.sum()), young_mass=float(dm[young].sum()))


def decide(reviews):
    """Require both diffusivities at each supplied resolution and choose one next age."""
    reviews = list(reviews)
    if not reviews:
        raise ValueError("No completed winds to review")
    model, end = reviews[0]["model"], reviews[0]["end"]
    if any(r["model"] != model or r["end"] != end or r["cadence"] != CADENCE for r in reviews):
        raise ValueError("Match the wind, inflow, labels, review age and survey cadence")
    for n in {r["n"] for r in reviews}:
        ds = sorted(r["diffusivity"] for r in reviews if r["n"] == n)
        if tuple(ds) != DIFFUSIVITIES:
            raise ValueError(f"Require both diffusivities exactly once for n={n}")

    ages = schedule(model["speed"], model["rout"])
    target, cap = ages[-2:]
    if end not in ages:
        raise ValueError(f"t={end} is not a scheduled review age")
    pending = any(r["events"] for r in reviews)
    next_end = None
    if any(r["guards"] for r in reviews):
        action, reason = "hold", "Boundary or parcel coverage needs review"
    elif end == FIRST:
        action, next_end, reason = "continue", COMMON, "Preserve the common comparison age"
    elif all(r["confined"] for r in reviews) and not pending:
        action, reason = "stop", "Confinement through the measured age"
    elif end < target:
        action, next_end, reason = "continue", target, "Reach the nominal wind horizon"
    elif pending and end < cap:
        action, next_end, reason = "continue", cap, "Follow late or unresolved events"
    elif pending:
        action, reason = "stop", "Extension limit reached with unresolved events"
    else:
        action, reason = "stop", "Comparison complete at the measured age"
    tw = model["rout"]/model["speed"]
    return dict(action=action, end=end, next_end=next_end, reason=reason, t_w=tw, fraction_of_t_w=end/tw,
                nominal_end=target, cap=cap, unresolved_at_cap=(pending and end == cap),
                reviews=reviews)
