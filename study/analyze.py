"""Summarize completed bubble archives. Run with python -m study.analyze DIR [--json FILE]."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from rincewind.diagnostics import POSTSHOCK_AGE, cooling_masks, hot_inflow, source_balance
from rincewind.geometry import describe, from_run
from rincewind.physics import COLD, GAMMA
from rincewind.radial import centers
from rincewind.turbulence import model_for

FRACTION_KEY = f"fraction_{POSTSHOCK_AGE:g}".replace(".", "")


def ratio(a, b):
    return a/b if b else None


def jump_check(t, radius, speed):
    """Compare a nine-output local slope to the jump speed, never bridging a gap."""
    if len(t) < 9:
        return {}
    windows = np.lib.stride_tricks.sliding_window_view
    times, radii = windows(t, 9), windows(radius, 9)
    good = np.all(np.isfinite(radii), axis=1) & np.isfinite(speed[4:-4])
    if not np.any(good):
        return dict(speed_samples=0)
    dt = times[good]-times[good].mean(axis=1, keepdims=True)
    slope = (radii[good]*dt).sum(axis=1)/(dt**2).sum(axis=1)
    err = np.abs(slope-speed[4:-4][good])
    return dict(speed_samples=int(good.sum()), speed_abs_error_p50=np.median(err),
                speed_abs_error_p95=np.percentile(err, 95))


def upstream_check(run, parcels):
    """Look for a hot upstream sample while the initial inflow at the front is cold."""
    r = centers(run["edges"][0], from_run(run))
    rho, v, p, _ = run["q"][0].T
    cold = COLD*run["cooling"][0, 0]

    def compare(prefix):
        radius, speed, sampled = (run[prefix+k] for k in ("radius", "speed", "T_pre"))
        initial = np.interp(radius, r, p/rho, left=np.nan, right=np.nan)
        checked = np.isfinite(initial) & np.isfinite(sampled) & np.isfinite(speed) & (speed > 0)
        return checked, checked & (initial <= cold) & (sampled > cold), initial

    checked, mismatch, initial = compare("shock_")
    frames = []
    for i in np.flatnonzero(mismatch):
        radius = run["shock_radius"][i]
        relative = run["shock_speed"][i] - np.interp(radius, r, v)
        frames.append(dict(t=run["t"][i], radius=radius, mach=run["shock_mach"][i],
                           mach_from_initial=relative/np.sqrt(GAMMA*initial[i])))
    result = dict(checked_frames=checked.sum(), mismatches=frames)
    # First passages can fall between outputs. Measure their mass independently.
    if parcels is not None and "parcel_shock_T_pre" in run:
        checked, mismatch, _ = compare("parcel_shock_")
        dm = parcels["dm"]
        hit = np.isfinite(run["parcel_t_shock"])
        result.update(checked_mass=dm[hit & checked].sum(), mismatch_mass=dm[hit & mismatch].sum(),
                      eligible_mismatch_mass=dm[parcels["eligible"] & mismatch].sum())
    return result


def events(run, summary):
    """Use the same age and temperature criterion as examples/parcel_plots.py."""
    end = run["t"][-1]
    shock, cold = run["parcel_t_shock"], run["parcel_t_cold"]
    shared = dict(cold=cold <= end, entry=run["parcel_t_entry"], accreted=run["parcel_t_acc"] <= end)
    if not summary["energy"]:
        return shared
    dm = np.diff(run["parcel_edges"])/run["inflow"]
    hit = shock <= end
    swept = hit & ~(run["parcel_t_source"] <= end)
    hot = hot_inflow(run)
    eligible, cooled = cooling_masks(run)
    summary.update(swept=dm[swept].sum(), first=dm[swept & hot & (cold <= end)].sum(),
                   recooled=dm[swept & ~hot & (run["parcel_t_post"] <= end)].sum(),
                   eligible=dm[eligible].sum(), eligible_labels=eligible.sum())
    summary[FRACTION_KEY] = ratio(dm[cooled].sum(), dm[eligible].sum())
    if eligible.sum() < 100:
        summary["flags"].append("fewer than 100 eligible labels")
    if "shock_radius" in run:
        front = np.isfinite(run["shock_radius"])
        summary["shock_frames"] = front.sum()
        summary["last_shock_time"] = run["t"][front][-1] if front.any() else None
        if not front[-1] and summary["mesh"].get("shell_mass", 0.) > 0.:
            summary["flags"].append("final shell without detected shock")
    if summary["mesh"].get("shell_untagged_ambient", 0.) > 0.02*summary["mesh"].get("shell_ambient", 0.):
        summary["flags"].append("shell labels without recorded shock passage")
    if hit.any():
        lo, hi = np.flatnonzero(hit)[[0, -1]]
        summary["missed_labels_inside_sweep"] = int((~hit[lo:hi]).sum())
        if hit[-1]:
            summary["flags"].append("last parcel swept")
        if summary["missed_labels_inside_sweep"]:
            summary["flags"].append("gaps in shock labels")
    return dict(**shared, dm=dm, swept=swept, eligible=eligible, cooled=cooled,
                outside=run["parcel_r"][-1] >= run["rsrc"])


def _turbulence_settings(archive):
    """Read the mixing model without loading its per-cell diagnostics."""
    if not any(k.startswith(("turbulence_", "turbulent_")) for k in archive.files):
        return {}
    if "turbulence_names" not in archive.files or "turbulence_parameters" not in archive.files:
        raise ValueError("Missing turbulence coefficient names or values")
    values = np.asarray(archive["turbulence_parameters"], dtype=float)
    if values.ndim != 1:
        raise ValueError("Expected a vector of turbulence coefficients")
    # The original six-coefficient model uses defaults for all later options.
    model = model_for(values.tolist())
    if not np.array_equal(archive["turbulence_names"], model._fields[:len(values)]):
        raise ValueError("Unrecognized turbulence coefficient names or order")
    return {"turbulence_"+k: v for k, v in model._asdict().items()}


def read_case(path):
    """Reduce one archive to small diagnostics and label masks before opening the next."""
    from .resolution import measure

    with np.load(path, allow_pickle=False) as archive:
        if "cold_U" in archive.files or "cold_classes" in archive.files:
            raise ValueError("Cloud archives require multiphase budget and control diagnostics")
        if "energy" not in archive:
            raise ValueError("no bubble metadata")
        turbulence = _turbulence_settings(archive)
        skip = {"parcel_T", "parcel_rho", "parcel_e_rad", "parcel_dlnK_rad", "parcel_dlnK_cond"}
        run = {k: archive[k] for k in archive.files
               if k not in skip and not k.startswith(("turbulence_", "turbulent_"))}

    t, q, u, edges = (run[k] for k in ("t", "q", "U", "edges"))
    if q.dtype != np.float64 or u.dtype != np.float64:
        raise ValueError("expected double precision q and U")
    if (not all(np.isfinite(x).all() for x in (t, q, u, edges, run["residual"], run["radiated"]))
            or not np.all(np.diff(t) > 0) or not np.all(np.diff(edges) > 0)
            or not np.all(q[..., ::2] > 0) or np.min(q[..., 3]) < -1.e-10 or np.max(q[..., 3]) > 1+1.e-10):
        raise ValueError("invalid times, mesh, state or budget")
    n = q.shape[1]
    end, m0 = t[-1], float(run["inflow"])
    energy = float(run["energy"])
    if (energy == 0) != bool(np.all(run["injection"] == 0)):
        raise ValueError("inconsistent wind injection")
    scale = np.abs(u).sum(1)
    scale = scale + scale[0] + t[:, None]*abs(run["source"]) + abs(run["outward"])
    scale[:, 1] += abs(run["force"])
    scale[:, 2] += abs(run["radiated"])
    residual = (abs(run["residual"])/np.maximum(scale, np.finfo(float).tiny)).max()
    flags = []
    if residual > 1.e-8:
        flags.append("budget residual")
    thermal_limit = float(run.get("thermal_limit", .05))
    if not np.all(run["thermal_peak"] <= thermal_limit):
        flags.append("thermal limit")

    cold = ((edges[-1, :-1] >= run["rsrc"]) &
            (q[-1, :, 2]/q[-1, :, 0] < COLD*run["cooling"][0, 0]))
    cold_mass = u[-1, cold, 0].sum()/m0
    ejecta = u[-1, cold, 3].sum()/m0
    contact = np.where(run["contact"] > run["rsrc"], run["contact"], np.nan)
    shock = run.get("shock_radius", np.full_like(t, np.nan))
    # Momentum change from t=0, retaining the different initial quadratures of each mesh.
    momentum = (u[:, :, 1]*(1-u[:, :, 3]/u[:, :, 0])).sum(axis=1)
    names = ("sonic", "alpha", "diffusivity", "spitzer", "saturation", "conductivity",
             "inflow", "cfl", "vc", "rsrc")
    physics = {k: run[k].item() for k in names}
    physics.update(describe(from_run(run)))
    physics.update(turbulence)
    physics.update(thermal_limit=thermal_limit, subcycle_enabled=bool(run.get("subcycle_enabled", True)))
    stats = dict(file=path.name, n=n, **physics, energy=energy, speed=run["speed"].item(),
                 fp=run["fp"].item(), end=end, seconds=run["seconds"].item(),
                 steps=run["steps"][-1], substeps=run["substeps"][-1], retries=run["retries"][-1],
                 contact=contact[-1], shock=shock[-1], radiated=run["radiated"][-1],
                 cold_ambient=cold_mass-ejecta, cold_ejecta=ejecta, max_residual=residual,
                 mesh=measure(run), flags=flags)
    if energy:
        median = stats["mesh"].get("shell_cells_p50")
        lower = stats["mesh"].get("shell_cells_p10")
        if median is not None and median < 4:
            flags.append("median cold shell width below 4 cells")
        elif lower is not None and lower < 4:
            flags.append("cold shell width below 4 cells at the 10th percentile")
        field = stats["mesh"].get("field_cells_p10")
        if run["field_cells"] >= 1 and field is not None and field < 1:
            flags.append("inner Field length below 1 cell at the 10th percentile")
    if energy and "shock_speed" in run:
        stats.update(jump_check(t, shock, run["shock_speed"]))
    if "launch_flux" in run:
        launch, inner = run["launch_flux"], run["inner_flux"]
        injected_mass, _, injected_energy = run["injection"]*end
        defect, losses = source_balance(run)
        stats.update(launch_energy_over_injected=launch[-1, 2]/injected_energy,
                     launch_mass_over_injected=launch[-1, 0]/injected_mass,
                     launch_wind_over_injected=launch[-1, 3]/injected_mass,
                     accreted_wind_over_injected=-inner[-1, 3]/injected_mass,
                     source_radiated_over_injected=losses[-1]/injected_energy,
                     source_energy_residual=abs(defect[:, 1]).max()/injected_energy)
        if not stats["source_energy_residual"] <= 1.e-8:
            flags.append("source energy residual")
    parcels = events(run, stats) if "parcel_edges" in run else None
    if parcels is None:
        flags.append("no parcel tracking")
    # The initial profile is a useful reference for expanding S=10 winds. It can drift at stall.
    if energy and stats["sonic"] == 10. and t[0] == 0. and "shock_T_pre" in run:
        upstream = stats["upstream"] = upstream_check(run, parcels)
        # Nearly every shock crosses this layer. Warn only if it matters for the cooling fraction.
        if upstream.get("eligible_mismatch_mass", 0.) > 0.02*stats.get("eligible", 0.):
            flags.append("hot upstream sample over initially cold inflow")

    # Only compare cases whose output times, label edges and physical models match.
    # Keep the derived mass scale and labels separate from the exact inputs.
    inputs = (tuple((k, v) for k, v in physics.items() if k != "inflow"),
              t.tobytes(), run["cooling"].tobytes(), float(run["inflow_cells"])/n)
    base = (inputs, m0, run["parcel_edges"].astype(np.float64, copy=False).tobytes() if parcels else None)
    stats["precursor_cells"] = int(run.get("precursor_cells", 0))
    stats["shell_cells"] = float(run.get("shell_cells", 0.))
    stats["outer_contact"] = bool(run.get("outer_contact", False))
    # Compare active mesh targets per cell across resolutions. The cooling
    # length target affects the grid only with Field-length refinement.
    cooling_cells = float(run["cooling_cells"]) if run["field_cells"] else 0.
    model = (energy, stats["speed"], stats["fp"], bool(run["fixed"]),
             float(run["field_cells"])/n, cooling_cells/n,
             stats["precursor_cells"]/n, stats["shell_cells"]/n, stats["outer_contact"]) if energy else ()
    return dict(stats=stats, base=base, model=model, parcels=parcels, contact=contact,
                shock=shock, injected=run["injection"][2]*end, dp=(momentum[-1]-momentum[0])/m0)


def pair(wind, control):
    """Mass and momentum in units of M0 and M0 v_circ, respectively."""
    w, c = wind["stats"], control["stats"]
    loss = w["radiated"]-c["radiated"]
    result = dict(control=c["file"], excess_radiated=loss, excess_over_injected=loss/wind["injected"],
                  ambient_dp=wind["dp"]-control["dp"])
    a, b = wind["parcels"], control["parcels"]
    if a is not None:
        use = a["swept"] & (a["entry"] == b["entry"])
        dm = a["dm"]
        result.update(unmatched=dm[a["swept"] & ~use].sum(),
                      wind_only=dm[use & a["cold"] & ~b["cold"]].sum(),
                      control_only=dm[use & b["cold"] & ~a["cold"]].sum(),
                      delayed=dm[use & b["accreted"] & a["outside"]].sum())
        if result["unmatched"]:
            w["flags"].append("unmatched parcel entries")
    return result


def difference(coarse, fine):
    """Fractional trajectory errors and signed coarse-minus-fine integrated differences."""
    a, b = coarse["stats"], fine["stats"]
    delta = dict(coarse=a["file"], fine=b["file"], refinement=b["n"]/a["n"],
                 radiated_rel=ratio(a["radiated"]-b["radiated"], b["radiated"]))
    for label in ("contact", "shock"):
        x, y = coarse[label], fine[label]
        both = np.isfinite(x) & np.isfinite(y)
        delta[label+"_common"] = both.sum()
        delta[label+"_unpaired"] = (np.isfinite(x) ^ np.isfinite(y)).sum()
        delta[label+"_p95"] = np.percentile(abs(x[both]/y[both]-1), 95) if both.any() else None
    for key in ("cold_ambient", "cold_ejecta", "first", "recooled", "swept", "launch_energy_over_injected",
                "launch_mass_over_injected", "launch_wind_over_injected", "accreted_wind_over_injected",
                "source_radiated_over_injected"):
        if key in a and key in b:
            delta[key] = a[key]-b[key]
    for key in ("shell_mass", "shell_ambient", "shell_ejecta", "t_shell"):
        if a["mesh"].get(key) is not None and b["mesh"].get(key) is not None:
            delta[key] = a["mesh"][key]-b["mesh"][key]
    if "pair" in a and "pair" in b:
        for key in ("excess_over_injected", "ambient_dp", "wind_only", "control_only", "delayed"):
            if key in a["pair"] and key in b["pair"]:
                delta[key] = a["pair"][key]-b["pair"][key]
    p, q = coarse["parcels"], fine["parcels"]
    if p is not None and a["energy"]:
        common = p["eligible"] & q["eligible"]
        dm = p["dm"][common]
        delta["common_eligible"] = dm.sum()
        change = p["cooled"][common].astype(float) - q["cooled"][common]
        delta["common_"+FRACTION_KEY] = ratio(dm @ change, dm.sum())
    return delta


def analyze(folder):
    runs, skipped, differences = [], {}, []
    controls, groups = defaultdict(list), defaultdict(list)
    for path in sorted(folder.glob("*.npz")):
        try:
            case = read_case(path)
        except (OSError, BadZipFile, EOFError, ValueError, KeyError, IndexError) as exc:
            skipped[path.name] = str(exc)
            continue
        stats = case["stats"]
        if not stats["energy"]:
            controls[case["base"], stats["n"]].append(case)
        groups[case["base"], case["model"]].append(case)
        runs.append(stats)
    for group in groups.values():
        group.sort(key=lambda x: x["stats"]["n"])
        levels = [case["stats"]["n"] for case in group]
        for case in group:
            stats = case["stats"]
            if levels.count(stats["n"]) > 1:
                stats["flags"].append("duplicate level")
            if stats["energy"]:
                matches = controls[case["base"], stats["n"]]
                if len(matches) == 1:
                    stats["pair"] = pair(case, matches[0])
                else:
                    stats["flags"].append("ambiguous control" if matches else "missing control")
        for a, b in zip(group, group[1:]):
            if all(levels.count(x["stats"]["n"]) == 1 for x in (a, b)):
                differences.append(difference(a, b))
    return dict(runs=runs, differences=differences, skipped=skipped)


def clean(value):
    """Use JSON null for unobserved events."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if not args.folder.is_dir():
        parser.error("Expected a directory of archives")
    if args.json and (args.json.suffix != ".json" or args.json.is_symlink()):
        parser.error("Choose a .json output file")
    report = clean(analyze(args.folder))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")

    def fmt(x):
        return "–" if x is None else f"{x:.5g}"

    print("archive  N  t  seconds  Rcd  Rfs  Erad  excess/Einj  first  recooled  delayed  [masses in M0]")
    for s in report["runs"]:
        p = s.get("pair", {})
        print(s["file"], s["n"], *(fmt(s[k]) for k in ("end", "seconds", "contact", "shock", "radiated")),
              fmt(p.get("excess_over_injected")), fmt(s.get("first")), fmt(s.get("recooled")),
              fmt(p.get("delayed")), ", ".join(s["flags"]))
    if report["differences"]:
        print("coarse  fine  p95|dRcd/Rcd|  p95|dRfs/Rfs|  dErad/Erad  dExcess/Einj  dFirst  dRecooled")
        for d in report["differences"]:
            print(d["coarse"], d["fine"], *(fmt(d.get(k)) for k in
                  ("contact_p95", "shock_p95", "radiated_rel", "excess_over_injected", "first", "recooled")))
    for path, error in report["skipped"].items():
        print("Skipped", path, error)


if __name__ == "__main__":
    main()
